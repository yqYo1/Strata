"""Screen the historical 33K thinking workloads on the retained DFlash2 engine."""

import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_primary_continuation as primary


bank, basis, clock, require = primary.bank, primary.basis, primary.clock, primary.require
gen, client = primary.continuation.suite.gen, primary.continuation.suite.official.d.client
KEY = 'dflash2_primary_33k_generation_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORDER = ('dflash2',)
WORKLOAD_ID = 'native_gdn_20261018'
INPUT_CASE = 'standard-v5-33k'
REFERENCE = 'e040c3929ef313801d0b55ccdb2850293d860950'
EXPECTED = {
    'regular-code': (33213, '92bce6ff9fb460ede481191d2d8042dd020cfe0cc41a56e3ca04966250b8d976'),
    'varied-prose': (33283, '7f7919cf23e0281b7b677c52e82cbbce8081a71017adad91669347b61833608d'),
}
MAX_OUTPUT = 16384
COUNTS = ('prompt_tokens', 'reused_tokens', 'read_tokens', 'generated_tokens', 'drafts_accepted', 'drafts_offered')
PLAN = dict(order=list(ORDER), input_case=INPUT_CASE, workload_id=WORKLOAD_ID, reference_commit=REFERENCE,
    workloads={name: dict(read=read, request_sha256=sha) for name, (read, sha) in EXPECTED.items()},
    scope='Run one independent retained-engine process with both historical v5 thinking workloads in their '
          'original order. Keep the current serving configuration, 262144 context, DFlash2 and four warmups.',
    admission='Verify the original request bodies and actual fresh counts, >=1024 output and >=256 draft '
              'offers per case. Check the actual mode10 short-side fallback, all-GPU BF16 residuals, checked '
              'prefill bank drain, and the native DFlash2 and expert routes. Stop on the first failed gate.',
    decision='Record prompt and decode time, client TTFT, counts and observed draft acceptance. One sample '
             'screens the <=40% prose band; repeated weak-case qualification and agent coverage are separate.')


def baseline():
    path = 'bench/results/2026-10-15-pr6-recovery-audit/upstream-status.json'
    previous = json.loads(basis.validation.git('show', REFERENCE + ':' + path))
    archived = previous['current_sync']['dflash2_cache_loan_generation_v1']
    require(archived['stage'] == 'closed' and len(archived['processes']) == 6
            and all(row['passed'] and row['complete'] and row['ownership_closed'] and not row['fresh_faults']
                    and {s['workload']: (s['read_tokens'], s['request_sha256']) for s in row['samples']} == EXPECTED
                    for row in archived['processes']), 'the historical 33K requests differ')
    return primary.retained.baseline()


def command(plan):
    root = Path(plan['root'])
    return ['/bin/sh', str(bank.P / 'bench.sh'), '--config', str(root / 'config.json'),
            '--port', str(plan['port']), '--long-generation-only', '--long-generation-input-case', INPUT_CASE,
            '--long-generation-max-tokens', str(MAX_OUTPUT), '--think', '--runs', '1', '--workload-id',
            WORKLOAD_ID, '--fail-fast-engine-error', '--ready-timeout', '600', '--out', str(root / 'bench')]


def read_suite(root, workload_id):
    path, = (root / 'bench').glob('*/results.json')
    result = bank.previous.read(path)
    output, params, identity = (result[k] for k in ('results', 'params', 'comparison_identity'))
    cohort = output['long_generation']
    journal = client.verify_request_journal(path.parent)
    workload = dict(workload_id=workload_id, nonce=workload_id, nonce_policy='fixed-id')
    require(result['complete'] and not output['failures'] and not output['skipped']
            and params['runs'] == 1 and params['think'] and params['long_generation_only']
            and cohort['complete'] and not cohort['diagnostic_subset'] and not cohort['speed_only']
            and cohort['thinking'] and cohort['reasoning_budget_tokens'] == 0 and cohort['max_tokens'] == MAX_OUTPUT
            and cohort['workload_version'] == identity['long_generation_version'] == 5
            and cohort['selected_workloads'] == list(EXPECTED) and cohort['temperature'] == 0
            and params['workload'] == identity['workload'] == workload
            and identity['client'] == client.client_fingerprint()
            and identity['context'] == result['machine']['context'] == 262144
            and journal['valid'] and journal['complete'] and not journal['pending'],
            'incomplete 33K suite or changed benchmark identity')
    events = [json.loads(line) for line in (path.parent / 'requests.jsonl').read_text().splitlines()]
    gen.warmup_reconciliation(events, tuple(EXPECTED), MAX_OUTPUT)
    samples = [dict(event['sample'], phase=event['phase'], run=event['run'], turn=event['turn'])
               for event in events if event['kind'] == 'result']
    rows = gen.collect_samples(cohort, MAX_OUTPUT)
    rates = {}
    for index, ((name, (read, sha)), row, sample) in enumerate(
            zip(EXPECTED.items(), rows, samples[-len(EXPECTED):], strict=True)):
        require((row['workload'], row['run'], row['order']) == (name, 0, index)
                and row['controller_eligible'] and sample['phase'] == 'long-generation/' + name
                and (row['read_tokens'], row['request_sha256']) == (read, sha)
                and row['prompt_tps_source'] == 'engine' and row['prompt_ms'] > 0
                and all(row[k] == sample[k] for k in (*COUNTS, 'request_sha256', 'prompt_ms', 'decode_ms', 'ttft_s')),
                'historical request body, current counts or timing differs')
        basis.comparison.require_valid_client_ttft(sample)
        sample.update(row)
        rates[name] = 1000 * row['generated_tokens'] / row['decode_ms']
    return dict(samples=samples, journal=journal, decode_rates=rates)


def prefill_route(frame, read):
    one = primary.speed.workspace.one
    rows, chunk = read - 1, primary.speed.CHUNK
    layout = one(frame, 'strata prefill: layer-major candidate, ')
    split = one(frame, 'strata MoE split admission: ')
    mode = one(frame, 'strata MoE window configuration: ')
    bank = one(frame, 'strata MoE expert bank: ')
    drain = one(frame, 'strata MoE expert bank complete: ')
    require(all(layout[k] == str(v) for k, v in dict(tokens=rows, chunk=chunk, residual_dtype='bf16',
                    residual_gpu_rows=rows, residual_gpu=rows * 20480, residual_host=0, residual_staging=0).items())
            and (mode['requested_mode'], mode['effective_mode']) == ('16', '10')
            and (split['active'], split['rows'], split['decode_changed']) == ('0', str(rows), '0')
            and bank['requested_slots'] == bank['effective_slots'] == drain['total_slots'] == str(primary.speed.SLOTS)
            and bank['staged'] == '1' and bank['general_map'] == 'private_scratch_never_published'
            and drain['final_drain'] == 'checked', 'the 33K ordinary prefill fallback or ownership differs')
    pieces = (rows + chunk - 1) // chunk
    primary.curve.check_attention(frame, rows, pieces)
    return dict(residual_gpu_rows=rows, mode=10, bank_slots=int(bank['effective_slots']),
                bank_h2d_requested_bytes=int(drain['requested_H2D_bytes']), direct_pieces=48 * pieces)


def routes(text, samples, arm, *, workloads=tuple(EXPECTED), ranking=None):
    require(arm == 'dflash2' and text.count('strata native head DPAS: ready=1 columns=4 layout=canonical') == 1
            and not re.search(r'(?m)^strata mtp: .*loaded|strata loan audit:|strata DFlash2 tap payload:|'
                              r'^strata (?:trace:|decode timing:)', text), 'unexpected DFlash2 route or observer')
    primary.continuation.standard.profiles.check_profile_startup(text, 'original', path=ranking)
    footer = primary.footer
    heads = list(re.finditer(footer.HEADER, text, re.M))
    copies = list(re.finditer(footer.COPY, text, re.M))
    require(len(heads) == len(copies) == len(samples), 'one native request and expert footer per client row')
    checked = {}
    for i, (head, copy, sample) in enumerate(zip(heads, copies, samples, strict=True)):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        require(head.end() <= copy.start() < end and tuple(map(int, head.groups())) == tuple(sample[k] for k in COUNTS),
                'native and client counts differ')
        if 'workload' in sample:
            counts = dict(zip(footer.COPY_KEYS, map(int, copy.groups()), strict=True))
            require(all(counts[k] == 0 for k in footer.COPY_KEYS[:6])
                    and 0 < counts['cpu_unique_misses'] <= counts['cpu_entries'], 'unexpected decode expert placement')
            frame = text[heads[i - 1].end() if i else 0:head.start()]
            checked[sample['workload']] = dict(prefill_route(frame, sample['read_tokens']), expert_work=counts)
    require(tuple(checked) == workloads, 'the selected long-generation handoffs are required')
    return checked


def decision(processes):
    process, = processes
    require(process['complete'] and process['passed'] and process['ownership_closed']
            and process['native_exit_code'] == 0 and not process['fresh_faults'], 'require a closed DFlash2 process')
    samples = {s['workload']: s for s in process['evidence']['samples'] if 'workload' in s}
    return dict(draft_acceptance={name: s['drafts_accepted'] / s['drafts_offered'] for name, s in samples.items()},
                weak_band_screen=5 * samples['varied-prose']['drafts_accepted']
                    <= 2 * samples['varied-prose']['drafts_offered'],
                decode_tps=process['evidence']['decode_rates'], weak_case_confirmed=False, adopted=False)


def experiment():
    ctx = primary.experiment()
    original_pins = ctx.pins
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER, ctx.WORKLOAD_ID = ROOT, KEY, THIS, ORDER, WORKLOAD_ID
    ctx.baseline, ctx.command, ctx.routes, ctx.protocol = baseline, command, routes, PLAN
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = read_suite, decision

    def pins(revision):
        values = original_pins(revision)
        file = bank.P / THIS
        require(file.read_bytes() == basis.validation.git('show', revision + ':' + THIS),
                'commit the exact 33K generation controller')
        values[THIS] = bank.sha(file)
        return values

    ctx.pins = pins
    return ctx


if __name__ == '__main__':
    clock.main(experiment())
