"""Verify native two-pass prefill and DFlash2 decode for a counted continuation."""

import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import dflash2_prefill_mode16_speed as control
import dflash2_prefill_sweep_speed as sweep
from dflash2_prefill_tap_kv_speed import tap_kv_counts


INPUT_CASE = 'near-capacity-v1-249857'
READ = 249857
MAX_OUTPUT = 11520
COUNTS = ('prompt_tokens', 'reused_tokens', 'read_tokens', 'generated_tokens',
          'drafts_accepted', 'drafts_offered')


def routes(text, samples, *, kv_policy):
    """Bind each long request's native placement and decode to its client row."""
    require, footer = control.require, control.clock.footer
    require(kv_policy in ('aligned', 'taps'), 'unknown continuation KV policy')
    require(text.count('strata native head DPAS: ready=1 columns=4 layout=canonical') == 1
            and not re.search(r'(?m)^strata (?:mtp: .*loaded|loan audit:|DFlash2 tap payload:|trace:|decode timing:)', text),
            'unexpected native head, drafter or observer')
    headers = list(re.finditer(footer.HEADER, text, re.M))
    copies = list(re.finditer(footer.COPY, text, re.M))
    require(len(headers) == len(copies) == len(samples), 'one native request and expert footer per client row')
    request_route = SimpleNamespace(READ=READ, capacity=sweep.capacity,
        clean_kv=tap_kv_counts if kv_policy == 'taps' else sweep.clean_kv)

    checked, start = {}, 0
    for i, (header, copy, sample) in enumerate(zip(headers, copies, samples, strict=True)):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        require(start <= header.start() and header.end() <= copy.start() < end
                and tuple(map(int, header.groups())) == tuple(sample[k] for k in COUNTS),
                'native request counts or expert footer differ from the client')
        frame = text[start:copy.end()]
        start = copy.end()
        if not sample['phase'].startswith('long-generation/'):
            continue
        name = sample['workload']
        require(name not in checked and sample['phase'] == 'long-generation/' + name
                and sample['prompt_tokens'] == sample['read_tokens'] == READ and sample['reused_tokens'] == 0
                and 1024 <= sample['generated_tokens'] <= MAX_OUTPUT,
                'the continuation did not process the planned fresh input and output extent')
        checked[name] = control.route(request_route, frame, dict(arm='two-direct'))
    require(checked, 'missing sustained native continuation')
    return checked


if __name__ == '__main__':
    import prefill_split_continuation as continuation

    root, workload_id, workload = sys.argv[1:]
    evidence = continuation.read_complete_suite(Path(root), workload_id,
        workloads=(workload,), input_case=INPUT_CASE, maximum_output=MAX_OUTPUT)
    print(json.dumps(evidence))
