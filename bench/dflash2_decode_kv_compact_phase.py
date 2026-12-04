"""Isolate width-four decode from preceding warmup work on the same engine."""

import fcntl
from hashlib import sha256
import re
import sys
import time
from pathlib import Path
from statistics import median

sys.dont_write_bytecode = True
import dflash2_decode_filtered_pilot as pilot
import dflash2_decode_kv_compact_trial as trial
from check_dflash2_model import request_ids, wire
from engine_once import identity, native_environment
from native_request_protocol import RequestProtocol

bank, primary, basis, require = trial.bank, trial.primary, trial.basis, trial.require
validation = basis.validation
model = primary.speed.generation.model
KEY = 'dflash2_decode_kv_compact_phase_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORDER = ('scalar', 'compact', 'compact', 'scalar')
PREVIOUS = 'a9a8174af09bced999484c4103661515a6e7cf54'
PLAN = dict(order=list(ORDER), previous=PREVIOUS, warmup_input=82, warmup_output=1,
            input=pilot.INPUT, output=pilot.OUTPUT, thinking=True,
            scope='Native server diagnostic on the same validated image. Use one fixed short, thinking-on '
                  'request followed by the exact 96K code body, capped at 128 outputs. Change only the '
                  'compact KV selector. Require zero width-four warmup replays.',
            decision='Require matched warmup and bounded outputs, draft and expert work, with the expected '
                     'routes and clean closure. Report every native prefill and first-token clock separately, '
                     'and report paired decode direction. This does not qualify the ordinary bench.sh route.',
            stop='Stop on first changed input, unexpected dispatch/work, runtime failure or fresh Xe fault.')


def inputs(revision):
    base = trial.baseline()
    previous = bank.previous.historic(PREVIOUS, 'dflash2_decode_kv_compact_speed_v2')
    require(previous['complete'] and previous['ownership_closed'] and not previous['active']
            and previous['decision']['repeated_decode_gain'] and not previous['decision']['prefill_and_ttft_preserved']
            and all(previous[key] == base[key] for key in ('native_source_commit', 'binary', 'driver', 'boot')),
            'require the rejected speed comparison on the exact candidate')
    context = trial.reference.jit_experiment()
    reader = trial.reference.previous.context.pin_reader(
        lambda rev: trial.pin_controls(context, rev),
        (THIS, pilot.THIS, 'tools/strata_bench.py', 'tools/long_generation_bench.py',
         'serve/frontend.py', *model.SOURCES))
    pins = reader(revision)
    cfg = primary.speed.generation.configuration(base, dict(root=str(ROOT), index=0))
    tokenizer = Path(cfg['tokenizer'])
    warm = request_ids(tokenizer)
    require(warm['thinking'] and len(warm['ids']) == PLAN['warmup_input']
            and warm['wire_sha256'] == validation.committed(bank.RESULT, (trial.SHORT,))['wire_sha256'],
            'recover the admitted thinking-enabled warmup')
    long, prompt = pilot.prompt(trial.reference.closed_jit_baseline(), tokenizer)
    payloads = (wire(warm['ids'], PLAN['warmup_output']), long)
    cases, environments = [], []
    for index, arm in enumerate(ORDER):
        root = ROOT / str(index)
        env = trial.arm_environment(context, base, dict(root=str(root), arm=arm, index=index))
        require(not any(key.startswith('UNITRACE_') for key in env), 'the diagnostic must be collector-free')
        env = native_environment(base, env)
        env.update(STRATA_TRACE='1', LD_DEBUG='libs', UR_ENABLE_LAYERS='UR_LAYER_PARAMETER_VALIDATION',
                   UR_LOG_VALIDATION=f'level:warning;flush:warning;output:file,{root / "validation.log"}')
        env.pop('UR_LOG_TRACING', None)
        cases.append(dict(arm=arm, root=str(root), command=[base['binary']['path'], '--serve', *cfg['args']],
                          environment_sha256=bank.signature(env)))
        environments.append(env)
    normalized = [{k: v.replace(case['root'], '<case>') for k, v in env.items() if k != trial.FLAG}
                  for case, env in zip(cases, environments, strict=True)]
    require(all(env == normalized[0] for env in normalized), 'another native setting differs between arms')
    selected = ('binary', 'native_source_commit', 'native_build_sha256', 'boot', 'driver',
                'runtime_manifest', 'expert_ranking', 'expert_ranking_sha256', 'compact_admission_sha256')
    return dict({k: base[k] for k in selected}, source_commit=revision, plan=PLAN, cases=cases,
                sources=dict(files=len(pins), sha256=bank.signature(pins)), prompt=prompt, limits=pilot.LIMITS,
                warmup_wire_sha256=sha256(payloads[0]).hexdigest()), environments, base, payloads


def request(io, payload, prompt, output):
    parser = RequestProtocol(prompt, output)
    start = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    for offset in range(0, len(payload), 256 << 10):
        io.send(payload[offset:offset + (256 << 10)])
    first = None
    while parser.done is None:
        parser.feed(io.line(120))
        if first is None and parser.tokens:
            first = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    require(first is not None and first > start, 'missing native first-token clock')
    return dict(read=prompt, generated=len(parser.tokens), output_sha256=bank.signature(parser.tokens),
                accepted=int(parser.done[6]), offered=int(parser.done[7]), prefill_ms=float(parser.done[3]),
                decode_ms=float(parser.done[4]), native_first_ms=(first - start) / 1e6)


def observations(text, arm, requests):
    require(requests[0]['offered'] == 0 and requests[1]['offered'] > 0,
            'unexpected speculation in the warmup or timed request')
    routes = trial.capture_routes(text, arm == 'compact')
    headers = list(re.finditer(primary.footer.HEADER, text, re.M))
    require(len(headers) == len(requests) == text.count('strata serve: KV_COMPACT_WINDOWS') == 2,
            'require exactly one warmup and one long request')
    counts = [trial.WINDOWS.findall(text, header.end(), headers[1].start() if i == 0 else len(text))
              for i, header in enumerate(headers)]
    require(len(counts[0]) == len(counts[1]) == 1 and counts[0][0] == '0' and int(counts[1][0]) > 0,
            'warmup used width four or the main request missed it')
    first_decode4 = [marker for marker in trial.CAPTURE.finditer(text)
                     if marker[1] == 'decode' and marker[2] == '4']
    require(len(first_decode4) == 1 and headers[0].end() < first_decode4[0].start() < headers[1].start(),
            'the width-four graph was not captured in the long request')
    require(len(re.findall(r'^strata prefill: layer-major candidate, [^\n]*'
                           rf'\bresidual_gpu_rows={pilot.INPUT - 1}\b[^\n]*\bresidual_host=0\b', text, re.M)) == 1,
            'require all-GPU BF16 residual placement for the long request')
    require(text.splitlines().count(
        f'strata prefill policy: requested=throughput route=layer-major tokens={pilot.INPUT - 1} chunk=8192') == 1,
        'unexpected long prefill route')
    require(text.count('strata DFlash2: eager, ') == 2, 'require DFlash2 on both requests')
    work = [list(map(int, entry)) for entry in re.findall(primary.footer.COPY, text, re.M)]
    require(len(work) == 2 and all(len(entry) == 8 for entry in work), 'missing expert-work counters')
    for header, row in zip(headers, requests, strict=True):
        require(tuple(map(int, header.groups())) ==
                (row['read'], 0, row['read'], row['generated'], row['accepted'], row['offered']),
                'native footer and actual wire results differ')
    return dict(width4_replays=[0, int(counts[1][0])], expert_work=work, captures=routes)


def matched_work(a, b):
    fields = ('read', 'generated', 'output_sha256', 'accepted', 'offered')
    return (a['routes']['width4_replays'] == b['routes']['width4_replays']
            and a['routes']['expert_work'] == b['routes']['expert_work']
            and all(all(x[k] == y[k] for k in fields)
                    for x, y in zip(a['requests'], b['requests'], strict=True)))


def decision(results):
    pairs = ((results[0], results[1]), (results[3], results[2]))
    times = ('prefill_ms', 'native_first_ms', 'decode_ms')
    matched = all(matched_work(a, b) for a, b in pairs)
    ratios = [{k: b['requests'][1][k] / a['requests'][1][k] for k in times} for a, b in pairs]
    return dict(matched_work=matched, long_time_ratios=ratios,
                median_long_time_ratio={k: median(r[k] for r in ratios) for k in times},
                repeated_decode_gain=matched and all(r['decode_ms'] < 1 for r in ratios),
                serving_qualified=False, adopted=False)


def run(row, environment, base, payloads, index, *, geometry=None, inspect=observations):
    case = row['cases'][index]
    root = Path(case['root'])
    require(not (root / 'execution.json').exists(), 'inspect any prior attempt before launch')
    out = dict(index=index, arm=case['arm'], host_probe_accepted=False)
    owner = model.owner_module.Owner(root / 'owned', lambda: bank.stage.write(
        root / 'execution.json', dict(active=bool(owner.active), commands=owner.commands)))
    cursor = pilot.profile.cursor()
    if geometry is None:
        geometry = ((PLAN['warmup_input'], PLAN['warmup_output']), (PLAN['input'], PLAN['output']))

    def exchange(io, entry):
        info = {}
        while (line := io.line(600)).startswith('INFO '):
            info.update(field.split('=', 1) for field in line.split()[1:])
        require(line == 'READY 262144 stop' and all(info.get(k) == v for k, v in model.INFO.items()),
                'unexpected native context, cache or drafter')
        proc = Path('/proc', str(entry['pid']))
        require((proc / 'exe').resolve() == Path(base['binary']['path']).resolve(), 'unexpected native executable')
        out['native_identity'] = identity(entry['pid'])
        out['requests'] = [request(io, payload, prompt, output)
                           for payload, (prompt, output) in zip(payloads, geometry, strict=True)]
        io.send(b'QUIT\n')
        io.exit(90)

    try:
        entry, _, stderr = owner.run('native', case['command'], environment, bank.P,
                                     interaction=exchange, **row['limits'])
        out['native_exit_code'] = entry['exit_code']
        require(model.owner_module.closed(entry) and entry['exit_code'] == 0, 'native process did not close normally')
        log = stderr.read_text()
        warnings = root / 'validation.log'
        proof = validation.preload_evidence(log, entry['pid'])
        require(proof['loader'] == base['native_validation_probe']['loader']['path']
                and (not warnings.exists() or warnings.stat().st_size == 0)
                and not re.search(r'(?m)^strata mtp: .*loaded|UR_RESULT_ERROR_|ZE_RESULT_ERROR_|teardown uncertain', log),
                'unexpected MTP or runtime validation')
        out['providers'] = bank.device.loaded_providers(log, dict(
            environment=environment, native_validation_probe=base['native_validation_probe'],
            runtime_manifest=base['runtime_manifest']))
        trial.reference.jit_profile(log, base['expert_ranking'])
        out['routes'] = inspect(log, case['arm'], out['requests'])
        out['host_probe_accepted'] = True
    except BaseException as error:
        out['error'] = repr(error)
    finally:
        validation.finish(out, owner, cursor, row['boot'])
        out['passed'] &= out.get('driver_after') == row['driver']
    return out


def save(row):
    bank.stage.write(ROOT / 'record.json', row)
    public = bank.previous.read(bank.RESULT)
    public[KEY] = row
    bank.stage.write(bank.RESULT, public)


def main(action):
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', '0', '1', '2', '3'),
            'use the pinned Python and one planned stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        if action == 'prepare':
            require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'fresh phase diagnostic only')
            revision = validation.git('rev-parse', 'HEAD').decode().strip()
            row, _, _, _ = inputs(revision)
            for case in row['cases']:
                for name in ('tmp', 'cache'):
                    (Path(case['root']) / name).mkdir(mode=0o700, parents=True)
            save(dict(row, stage='prepared', outcomes=[], active=False, complete=False,
                      passed=False, ownership_closed=True))
            return
        row = bank.previous.read(ROOT / 'record.json')
        frozen, environments, base, payloads = inputs(row['source_commit'])
        index = int(action)
        require(row == validation.committed(bank.RESULT, (KEY,)) and all(row[k] == v for k, v in frozen.items())
                and row['stage'] in ('prepared', 'running') and row['ownership_closed'] and not row['active']
                and len(row['outcomes']) == index, 'commit the exact next diagnostic process')
        out = run(row, environments[index], base, payloads, index)
        if out['passed'] and row['outcomes'] and not matched_work(row['outcomes'][0], out):
            out.update(passed=False, error='bounded request work differs from the first control')
        row['outcomes'].append(out)
        closed = out['passed'] and index == len(ORDER) - 1
        row.update(stage='closed' if closed else 'running' if out['passed'] else 'failed',
                   passed=closed, complete=closed, ownership_closed=out['ownership_closed'])
        if closed:
            row['decision'] = decision(row['outcomes'])
        save(row)
        require(out['passed'], out.get('error', 'phase diagnostic failed'))
        print(f'{index} {out["arm"]} closed.', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
