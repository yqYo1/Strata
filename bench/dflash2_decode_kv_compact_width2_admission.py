"""Check real width-two replay on one bounded short/long/short DFlash2 sequence."""

import fcntl
import re
import sys
from bisect import bisect_left
from pathlib import Path

sys.dont_write_bytecode = True
import dflash2_decode_kv_compact_long_trial as previous
import dflash2_decode_kv_compact_width2_build as build
import dflash2_decode_kv_width3_admission as recovered
from check_dflash2_model import request_ids, wire
from engine_once import native_environment


bank, primary, require, trial, phase = previous.bank, previous.primary, previous.require, previous.trial, previous.phase
validation = previous.validation
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_kv_compact_width2_admission_v1'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('host', 'long', 'long2')
GEOMETRY = ((82, 32), (recovered.READ, recovered.OUTPUT), (82, 32))
THRESHOLD = 20480
WIDTH2 = re.compile(r'^strata serve: KV_COMPACT_WIDTH2 windows=(\d+) replays=(\d+)$', re.M)
PLAN = dict(order=list(ORDER), requests=[list(x) for x in GEOMETRY], thinking=True,
            scope='Native GEN on the same coherent build. Use the original official prose prompt after one short request. '
                  'Only long2 adds width two above 20,480 cells. Both arms retain long-context width four.',
            decision='Require matching output IDs, drafts, per-request work, width-two/four window counts and actual '
                     'width-four replays. Require width-two capture and nonzero replay only in the candidate long request.',
            stop='Stop on the first ownership, driver, validation, dispatch or parity failure. This is a bounded admission.')


def inspect(text, arm, requests):
    headers = list(re.finditer(primary.footer.HEADER, text, re.M))
    ends = [header.start() for header in headers]
    require(len(headers) == len(requests) == len(GEOMETRY), 'every request needs one native footer')
    expected_prefill = (f'strata prefill policy: requested=throughput route=layer-major '
                        f'tokens={recovered.READ - 1} chunk={recovered.CHUNK}')
    require(text.splitlines().count(expected_prefill) == 1, 'the long request did not use dedicated prefill')
    captures = list(trial.CAPTURE.finditer(text))
    scores = trial.suite.score_routes(text, grid=False)
    plain = [trial.kv.KV_PLAN.fullmatch(line[len(trial.kv.PREFIX):]) for line in text.splitlines()
             if line.startswith(trial.kv.PREFIX)]
    require(len(captures) == len(scores) == len(plain) == text.count('strata verify KV_COMPACT:'),
            'incomplete capture or KV plan evidence')
    long_width2 = 0
    for marker, score, scalar in zip(captures, scores, plain, strict=True):
        index = bisect_left(ends, marker.start())
        require(index < len(requests), 'capture after the last request')
        phase_name, width, enabled, calls = marker[1], *map(int, marker.groups()[1:])
        selected = (requests[index]['read'] > THRESHOLD and phase_name == 'decode'
                    and (width == 4 or (width == 2 and arm == 'long2')))
        layers = score['reference_calls']
        require(scalar is not None and scalar[1] == phase_name == score['phase']
                and int(scalar[2]) == width == score['width'] and enabled == 1
                and calls == (layers if selected else 0)
                and tuple(map(int, scalar.groups()[2:])) == (0, layers - calls, 0),
                'captured graph did not use the intended KV resolver')
        long_width2 += int(index == 1 and phase_name == 'decode' and width == 2 and layers > 0)

    route = dict(width2_windows=[], width2_replays=[], width4_replays=[], compact4_replays=[], expert_work=[])
    for index, (header, row) in enumerate(zip(headers, requests, strict=True)):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        footer = text[header.end():end]
        w2, = WIDTH2.findall(footer)
        w4, = trial.WINDOWS.findall(footer)
        c4, = previous.REPLAYS.findall(footer)
        work, = re.findall(primary.footer.COPY, footer, re.M)
        total2, used2, total4, used4 = *map(int, w2), int(w4), int(c4)
        long = row['read'] > THRESHOLD
        require(tuple(map(int, header.groups())) == (row['read'], 0, row['read'], row['generated'],
                                                    row['accepted'], row['offered'])
                and used2 == (total2 if long and arm == 'long2' else 0)
                and used4 == (total4 if long else 0), 'fresh extent, draft totals or replay counts changed')
        route['width2_windows'].append(total2)
        route['width2_replays'].append(used2)
        route['width4_replays'].append(total4)
        route['compact4_replays'].append(used4)
        route['expert_work'].append(list(map(int, work)))
    require((arm != 'long2' or long_width2 > 0) and route['width2_windows'][1] > 0 and route['width4_replays'][1] > 0,
            'the recovered prose must exercise both verifier widths')
    require(text.count('strata serve: KV_COMPACT_WIDTH2') == len(headers), 'unaccounted width-two audit')
    return route


def inputs(revision):
    reference = trial.reference.closed_jit_baseline()
    engine = bank.previous.read(build.ROOT / 'record.json')
    cfg = build.context()
    cfg.check(engine)
    require(cfg.legacy.retained.closed(engine, 'built'), 'finish the complete width-two build')
    base = dict(reference, binary=engine['binaries']['strata'], native_source_commit=engine['native_source_commit'],
                native_build_sha256=bank.signature(cfg.builder.compact(engine)))
    context = trial.reference.jit_experiment()
    controls = trial.reference.previous.context.pin_reader(
        lambda rev: previous.pins(context, rev),
        (THIS, build.THIS, recovered.THIS, 'tools/strata_tokenizer.py', 'serve/frontend.py',
         'tools/strata_bench.py', 'tools/long_generation_bench.py', 'tools/ab_engine.py'))
    pins = controls(revision)
    config = primary.speed.generation.configuration(base, dict(root=str(ROOT), index=0))
    tokenizer = Path(config['tokenizer'])
    short = request_ids(tokenizer)
    require(short['thinking'] and (len(short['ids']), short['generated']) == GEOMETRY[0]
            and short['wire_sha256'] == validation.committed(bank.RESULT, (trial.SHORT,))['wire_sha256'],
            'recover the original short, thinking-enabled request')
    ids, prompt = recovered.prompt(tokenizer)
    short_wire = wire(short['ids'], short['generated'])
    payloads = (short_wire, wire(ids, GEOMETRY[1][1]), short_wire)
    cases, envs = [], []
    for index, arm in enumerate(ORDER):
        root = ROOT / arm
        plan = dict(root=str(root), arm=arm, index=index)
        env = trial.arm_environment(context, base, plan)
        binary = engine['binaries'][build.original.POLICY] if arm == 'host' else base['binary']
        command = [binary['path']]
        if arm != 'host':
            env = native_environment(base, dict(env, **{trial.FLAG: arm}))
            env.update(STRATA_TRACE='1', LD_DEBUG='libs', UR_ENABLE_LAYERS='UR_LAYER_PARAMETER_VALIDATION',
                       UR_LOG_VALIDATION=f'level:warning;flush:warning;output:file,{root / "validation.log"}')
            env.pop('UR_LOG_TRACING', None)
            command += ['--serve', *config['args']]
        envs.append(env)
        cases.append(dict(arm=arm, root=str(root), command=command, binary=binary,
                          environment_sha256=bank.signature(env), limits=phase.pilot.LIMITS))
    effective = [{k: v.replace(case['root'], '<case>') for k, v in env.items() if k != trial.FLAG}
                 for case, env in zip(cases[1:], envs[1:], strict=True)]
    require(effective[0] == effective[1], 'a setting other than the KV selector differs between native arms')
    fields = {k: base[k] for k in ('boot', 'driver', 'binary', 'native_source_commit', 'native_build_sha256')}
    return dict(fields, source_commit=revision, source_inputs=dict(files=len(pins), sha256=bank.signature(pins)),
                plan=PLAN, prompt=prompt, short_wire_sha256=short['wire_sha256'], cases=cases,
                limits=phase.pilot.LIMITS), envs, base, payloads


def publish(row):
    bank.stage.write(ROOT / 'record.json', row)
    current = bank.previous.read(bank.RESULT)
    current[KEY] = row
    bank.stage.write(bank.RESULT, current)


def main(action):
    require(sys.executable == previous.basis.reference.model.PYTHON and action in ('prepare', *ORDER),
            'use the pinned interpreter and one admission stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        if action == 'prepare':
            require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'fresh admission only')
            revision = validation.git('rev-parse', 'HEAD').decode().strip()
            fields, _, _, _ = inputs(revision)
            for case in fields['cases']:
                for name in ('tmp', 'cache'):
                    (Path(case['root']) / name).mkdir(parents=True, mode=0o700)
            publish(dict(fields, stage='prepared', outcomes={}, active=False, complete=False,
                         passed=False, ownership_closed=True))
            return
        row = bank.previous.read(ROOT / 'record.json')
        fields, envs, base, payloads = inputs(row['source_commit'])
        index = ORDER.index(action)
        require(row == validation.committed(bank.RESULT, (KEY,)) and all(row[k] == v for k, v in fields.items())
                and row['stage'] in ('prepared', 'running') and row['ownership_closed'] and not row['active']
                and tuple(row['outcomes']) == ORDER[:index], 'commit the exact preceding admission stage')
        if action == 'host':
            def inspect_host(stdout, stderr, _out):
                require(stdout.startswith('verify-window-policy: passed ') and not stderr.strip(),
                        'same-build host policy failed')
            out = trial.suite.run_case(row['cases'][index], envs[index], None, base, inspect_host, validate_device=False)
        else:
            out = phase.run(row, envs[index], base, payloads, index, geometry=GEOMETRY, inspect=inspect)
            if action == 'long2' and out['passed']:
                control = row['outcomes']['long']
                route = out['routes']
                if not (phase.matched_work(control, out)
                        and all(control['routes'][k] == route[k] for k in ('width2_windows', 'compact4_replays'))):
                    out.update(passed=False, error='width-two candidate changed output, work or width-four replay')
        row['outcomes'][action] = out
        closed = action == ORDER[-1] and out['passed']
        row.update(stage='closed' if closed else 'running' if out['passed'] else 'failed',
                   passed=closed, complete=closed, ownership_closed=out['ownership_closed'])
        publish(row)
        require(out['passed'], out.get('error', 'model admission failed'))


if __name__ == '__main__':
    main(*sys.argv[1:])
