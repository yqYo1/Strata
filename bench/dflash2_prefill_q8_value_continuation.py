"""Check sustained DFlash2 generation across the measured Q8 residency crossover."""

import fcntl
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode = True
import dflash2_prefill_q8_value_context as physical
import dflash2_prefill_q8_value_speed as timing
import prefill_split_continuation as continuation


bank, basis, require = timing.bank, timing.basis, timing.require
bench, clock = timing.bench, timing.clock
KEY = 'dflash2_prefill_q8_value_continuation_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORDER = timing.ORDER
WORKLOADS = continuation.WORKLOADS
WORKLOAD_ID = 'q8-crossover-v1'
INPUT_CASE = bench.long_generation.Q8_CROSSOVER_INPUT_CASE
MAX_OUTPUT = bench.long_generation.MAX_OUTPUT_TOKENS
COUNTS = ('prompt_tokens', 'reused_tokens', 'read_tokens', 'generated_tokens',
          'drafts_accepted', 'drafts_offered')
DECODE_COUNTS = (*COUNTS[3:], *clock.footer.COPY_KEYS[6:])
FRAME_KEY = 'dflash2_prefill_q8_context_frames_v2'
FRAME_CONTROLLER = 'bench/dflash2_prefill_q8_context_frames.py'
PLAN = dict(order=list(ORDER), workloads=list(WORKLOADS), read=timing.READ,
    context=262144, max_output=MAX_OUTPUT, thinking=True, sampling='greedy', warmup='standard',
    scope='Three opposite-order pairs on the exact physical-context checked binary. Only Q8 value '
          'scratch storage changes. Compare the first long code request and subsequent long prose '
          'request within their own matched workload and position.',
    gates='Require the exact body hashes before streaming, complete visible answers and at least '
          '1024 generated tokens including thinking. Check both resident passes or the single spill, '
          'each QSA dispatch, 2046 DFlash2 tail rows and the native decode footer.',
    decision='For each workload record all paired PP, TTFT and TG ratios, the differing decode counters '
             'and observed draft classes. Decode preservation requires matched measured work in all '
             'three pairs, a geometric mean TG ratio of at least one and fewer than two paired losses. '
             'Report observed rates, strong/weak coverage and the 70 tok/s threshold separately.',
    stop='Refuse changed assets, requests or providers. Stop the cohort after a route, workload, '
         'ownership, validation or Xe fault failure.')


def baseline():
    native, measured, build_sha = physical.runtime(historical=True)
    context = basis.validation.committed(bank.RESULT, (physical.KEY,))
    require(timing.legacy.closed(context) and context['build_sha256'] == build_sha
            and context['binary'] == native['binaries']['strata']
            and context['capacity_result_sha256'] == measured['capacity_result_sha256']
            and tuple(context['outcomes']) == physical.original.ORDER
            and all(case['passed'] and case['complete'] and case['ownership_closed']
                    and case['native_exit_code'] == 0 and not case['fresh_faults']
                    for case in context['outcomes'].values())
            and context['outcomes']['fresh']['requests']['fill']['state']['L'] == '262144'
            and context['outcomes']['parked']['requests']['restore-full']['snapshot']['result'] == 'PASS'
            and context['outcomes']['stop']['cancelled']['retry_from_zero'],
            'require the exact compact full-context, RESTORE and STOP qualification')
    frames = basis.validation.committed(bank.RESULT, (FRAME_KEY,))
    require(frames['build_sha256'] == build_sha and frames['context_source'] == context['source_commit']
            and tuple(stage['arm'] for stage in frames['stages']) == physical.original.ORDER
            and all(stage['original_outcome_sha256'] == bank.signature(context['outcomes'][stage['arm']])
                    for stage in frames['stages']),
            'require the committed state attribution audits for the same context outcomes')
    row = timing.baseline(historical=True)
    require(row['binary'] == context['binary'] and row['native_build_sha256'] == build_sha
            and row['native_source_commit'] == context['native_source_commit'],
            'sustained comparison does not use the qualified native build')
    return dict(row, context_result_sha256=bank.signature(context), context_frames_sha256=bank.signature(frames),
                capacity_result_sha256=measured['capacity_result_sha256'])


def count_wires(assets, *, input_case=INPUT_CASE, workload_id=WORKLOAD_ID):
    """Use the production constructor and a real tokenizer without inference."""
    files = {Path(name): item['sha256'] for name, item in assets.items() if '/tokenizer/' in name}
    require(len(files) == len(timing.TOKENIZER_NAMES)
            and {file.name for file in files} == timing.TOKENIZER_NAMES
            and all(bank.sha(file) == sha for file, sha in files.items()), 'tokenizer assets differ')
    folder, = {file.parent for file in files}
    vocab = json.loads((folder / 'vocab.json').read_text())
    tokens = [None] * len(vocab)
    for piece, index in vocab.items():
        tokens[index] = piece
    tokenizer = timing.strata_tokenizer.Tokenizer(tokens, (folder / 'merges.txt').read_text().split('\n'),
        json.loads((folder / 'token_type.json').read_text()))
    read = bench.long_generation.COUNTED_INPUTS[input_case][1]
    service = timing.Service(timing.MockEngine(tokenizer, workload_id, max_context=PLAN['context']),
                             tokenizer, timing.ChatTemplate(folder / 'chat_template.jinja'))

    def count(_base, _key, body, _timeout):
        normalized, tools, kwargs = timing.openai_to_messages(service.with_shared(json.loads(body), 'openai'))
        return len(service.encode_prompt(normalized, tools, kwargs, store=False))

    class WireReady(Exception):
        pass

    wires = {}
    for name in WORKLOADS:
        suite = bench.Suite('', '', PLAN['context'], 1, True, log=lambda _: None,
            want_long_generation=True, long_generation_only=True, standard_warmup=True,
            generation_input_case=input_case, generation_workload=name,
            generation_max_tokens=MAX_OUTPUT, workload_id=workload_id)
        with patch.object(bench, 'count_chat_body_tokens', side_effect=count), \
                patch.object(bench, 'chat', side_effect=WireReady) as chat:
            try:
                suite.run_long_generation()
            except WireReady:
                pass
        require(chat.call_count == 1, 'require one exact counted body without inference')
        wire = chat.call_args.kwargs['payload']
        proof = suite.frozen_generation_inputs[('long-generation/' + name, 0)]
        sha = hashlib.sha256(wire).hexdigest()
        require(proof['counted_input_tokens'] == read and proof['body_sha256'] == sha,
                'counted continuation body differs from the frozen input')
        wires[name] = sha
    require(len(set(wires.values())) == len(WORKLOADS)
            and all(bank.sha(file) == sha for file, sha in files.items()), 'counted wires or tokenizer changed')
    return wires


def routes(text, samples, arm, *, read=timing.READ, route_reader=timing.request_route):
    require(text.count('strata native head DPAS: ready=1 columns=4 layout=canonical') == 1
            and not re.search(r'(?m)^strata (?:mtp: .*loaded|loan audit:|DFlash2 tap payload:|trace:|decode timing:)', text),
            'unexpected decode provider or timing observer')
    headers = list(re.finditer(clock.footer.HEADER, text, re.M))
    copies = list(re.finditer(clock.footer.COPY, text, re.M))
    checked, start = {}, 0
    for head, copy, sample in zip(headers, copies, samples, strict=True):
        actual = tuple(map(int, head.groups()))
        require(start <= head.start() < head.end() <= copy.start()
                and actual == tuple(sample[k] for k in COUNTS), 'native and API request work differs')
        frame, start = text[start:copy.end()], copy.end()
        if sample['phase'].startswith('long-generation/'):
            name = sample['workload']
            require(name not in checked and actual[:3] == (read, 0, read)
                    and actual[3] >= bench.long_generation.MIN_OUTPUT_TOKENS,
                    'unexpected counted generation request')
            checked[name] = route_reader(frame, dict(arm=arm))
    require(tuple(checked) == WORKLOADS, 'expected both verified Q8 routes')
    return checked


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks'])
                     for p in processes}) == len(ORDER)
            and all(p['passed'] and p['complete'] and p['ownership_closed'] and not p['fresh_faults']
                    and p['native_exit_code'] == 0 for p in processes), 'require six independently closed processes')
    comparisons = {name: [] for name in WORKLOADS}
    classes = {}
    for arm in ('padded', 'compact'):
        cases = {name: dict(requests=[s for p in processes if p['arm'] == arm
                                     for s in p['evidence']['samples'] if s.get('workload') == name])
                 for name in WORKLOADS}
        classes[arm] = bench.long_generation.classify_pair(cases, len(ORDER) // 2)
    for left, right in zip(processes[::2], processes[1::2], strict=True):
        padded, compact = (left, right) if left['arm'] == 'padded' else (right, left)
        for name in WORKLOADS:
            a, b = (next(s for s in p['evidence']['samples'] if s.get('workload') == name)
                    for p in (padded, compact))
            require(a['request_sha256'] == b['request_sha256'], 'paired bodies differ')
            tg = [p['evidence']['decode_rates'][name] for p in (padded, compact)]
            baseline = (*(a[k] for k in COUNTS[3:]), *padded['routes'][name]['decode_cpu'])
            candidate = (*(b[k] for k in COUNTS[3:]), *compact['routes'][name]['decode_cpu'])
            changed = {field: [before, after] for field, before, after in
                       zip(DECODE_COUNTS, baseline, candidate, strict=True) if before != after}
            comparisons[name].append(dict(prompt_time_ratio=b['prompt_ms'] / a['prompt_ms'],
                ttft_ratio=b['ttft_s'] / a['ttft_s'], rates=tg, decode_rate_ratio=tg[1] / tg[0],
                matched_decode_work=not changed, changed_decode_counters=changed))
    by_workload = {name: dict(pairs=pairs,
        prefill_wins=sum(p['prompt_time_ratio'] < 1 for p in pairs),
        ttft_ratio_median=statistics.median(p['ttft_ratio'] for p in pairs),
        matched_decode_pairs=sum(p['matched_decode_work'] for p in pairs),
        decode_losses=sum(p['decode_rate_ratio'] < 1 for p in pairs),
        decode_geomean=statistics.geometric_mean(p['decode_rate_ratio'] for p in pairs))
        for name, pairs in comparisons.items()}
    draft_coverage = all(c['qualified'] for c in classes.values())
    preserved = all(x['matched_decode_pairs'] == len(x['pairs'])
                    and x['decode_geomean'] >= 1 and x['decode_losses'] < 2 for x in by_workload.values())
    return dict(workloads=by_workload, observed_draft_classes=classes, adopted=False,
        draft_class_coverage=draft_coverage, decode_preservation_screen=preserved,
        handoff_screen_passed=draft_coverage and preserved,
        sustained_70_all_compact=all(p['rates'][1] >= 70 for pairs in comparisons.values() for p in pairs))


def configure_exact_requests(ctx, wires, *, input_case, workload_id, selector):
    require(set(wires) == set(WORKLOADS), 'missing frozen generation work')
    hashes = [wires[name] for name in WORKLOADS]
    bench.long_generation.validate_exact_body_hashes(hashes, input_case, None, 1)
    former_current = ctx.current

    def command(plan):
        root = Path(plan['root'])
        args = ['/bin/sh', str(bank.P / 'bench.sh'), '--config', str(root / 'config.json'),
                '--port', str(plan['port']), '--long-generation-only', '--think', '--runs', '1',
                '--long-generation-input-case', input_case, '--standard-warmup',
                '--long-generation-max-tokens', str(MAX_OUTPUT), '--workload-id', workload_id,
                '--fail-fast-engine-error', '--ready-timeout', '600', '--out', str(root / 'bench')]
        for sha in hashes:
            args.extend(('--long-generation-body-sha256', sha))
        return args

    def current(row):
        layouts = []
        for plan in row['plans']:
            env = ctx.environment(row, plan)
            require(env.pop(selector) == plan['arm'], 'wrong prefill selector')
            config = ctx.configuration(row, plan)
            layouts.append(json.dumps(dict(env=env, config=config), sort_keys=True).replace(plan['root'], '<process>'))
        require(len(set(layouts)) == 1, 'another setting differs between the two arms')
        return former_current(row)

    def evidence(root, identity):
        result = continuation.read_complete_suite(root, identity, input_case=input_case,
                                                  maximum_output=MAX_OUTPUT, standard_warmup=True)
        require({s['workload']: s['request_sha256'] for s in result['samples'] if 'workload' in s}
                == wires, 'native run did not use the committed generation bodies')
        return result

    ctx.command, ctx.current = command, current
    return evidence


def experiment(wires):
    ctx = clock.experiment()
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.WORKLOAD_ID, ctx.protocol, ctx.routes = WORKLOAD_ID, PLAN, routes
    ctx.baseline = lambda: dict(baseline(), request_hashes=wires)
    ctx.configuration, ctx.environment = timing.legacy.configuration, timing.environment
    profiles = continuation.standard.profiles
    ctx.pins = timing.legacy.sweep.adapters.pin_reader(timing.experiment(preparing=False).pins, (
        THIS, FRAME_CONTROLLER, physical.THIS, physical.original.THIS, physical.aligned.THIS, clock.THIS,
        continuation.THIS, continuation.standard.THIS, profiles.THIS, *profiles.profile.SOURCES))
    evidence = configure_exact_requests(ctx, wires, input_case=INPUT_CASE, workload_id=WORKLOAD_ID,
                                        selector=timing.SELECTOR)
    ctx.evidence_reader = SimpleNamespace(read_complete_suite=evidence, decide=decision)
    return ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON
            and action in ('prepare', 'host', *map(str, range(len(ORDER)))), 'use the pinned interpreter and stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        if action == 'prepare':
            require(not ROOT.exists(), 'fresh sustained comparison only')
            clock.prepare(experiment(count_wires(baseline()['model_assets'])))
        else:
            recorded = basis.validation.committed(bank.RESULT, (KEY,))
            ctx = experiment(recorded['request_hashes'])
            if action == 'host':
                basis.comparison.host(ctx)
            else:
                ctx.run(int(action))
