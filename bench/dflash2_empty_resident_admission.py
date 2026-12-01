"""Qualify the audited empty-resident graph in a short DFlash2 request."""

import fcntl
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True

import dflash2_primary_continuation as continuation
import dflash2_primary_retained as retained
import dflash2_empty_resident_build as build
from check_dflash2_model import request_ids
from engine_once import native_environment

bank, require = build.bank, build.require
validation = bank.basis.validation
device = continuation.speed.generation.model
builder = build.builder
KEY = 'dflash2_empty_resident_admission_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORDER = ('0', '1')
FLAG = build.PLAN['startup_setting']
AUDIT = 'STRATA_SYCL_DFLASH2_EMPTY_RESIDENT_AUDIT'
PLAN = dict(order=list(ORDER), input=82, output=32,
            scope='Separate native processes with the same 82 fresh thinking input tokens and 32 outputs.',
            admission='Require real width-four decode graph execution, 15 captured alternatives only in '
                      'the enabled arm, positive bypasses there, and matching output IDs and draft counts.',
            stop='Stop on source, ownership, route, parity, validation or new GPU fault failure. No timing claim.')


def native_build():
    row = bank.previous.read(build.ROOT / 'record.json')
    build.check(row)
    identity = bank.signature(builder.compact(row))
    checks = validation.committed(bank.RESULT, (build.CHECKS_KEY,))
    require(retained.closed(row, 'built') and checks['complete'] and checks['passed'] and checks['ownership_closed']
            and checks['native_source_commit'] == row['native_source_commit'] == build.SOURCE
            and checks['build_sha256'] == identity
            and [case['name'] for case in checks['fixtures']] == [build.HOST, build.DEVICE]
            and all(case['exit_code'] == 0 and case['passed'] and not case['fresh_faults']
                    and case['binary'] == row['binaries'][case['name']] for case in checks['fixtures']),
            'require the exact completed build and both same-build fixtures')
    return row, identity


def capture_routes(text, arm, *, audited=True):
    captures = list(re.finditer(
        r'(?m)^strata verify: captured the (\d+)-token window in (\d+) event-completed segments\n'
        r'strata verify: phase=(prompt|decode) tokens=(\d+) q6_reference_calls=\d+ q6_columns_calls=\d+$', text))
    routes = []
    for index, match in enumerate(captures):
        end = captures[index + 1].start() if index + 1 < len(captures) else len(text)
        section = text[match.end():end]
        width, segments, phase, phase_width = match.groups()
        require(width == phase_width, 'phase and width mismatch')
        count = re.findall(r'(?m)^strata verify: (\d+) empty resident decode graphs captured$', section)
        target = width == '4' and segments == '49' and phase == 'decode'
        require(count == (['15'] if target and arm == '1' else []), 'unexpected alternate graph family')
        free = re.findall(r'(?m)^strata verify: capture (\d+) tokens (\d+\.\d+) ms, free VRAM (\d+\.\d+) MiB$', section)
        require(len(free) == 1 and free[0][0] == width, 'missing actual graph capture memory reading')
        routes.append(dict(phase=phase, width=int(width), segments=int(segments),
                           extra_graphs=int(count[0]) if count else 0,
                           capture_ms=float(free[0][1]), free_vram_mib=float(free[0][2])))
    require(any(r['width'] == 4 and r['phase'] == 'decode' for r in routes), 'missing width-four decode capture')
    rows = re.findall(r'(?m)^strata verify DFLASH2_EMPTY_RESIDENT: width=4 launches=(\d+) bypassed=(\d+)$', text)
    require(len(rows) == int(audited), 'unexpected lifetime dispatch audit')
    if not audited:
        return dict(captures=routes)
    launches, bypassed = map(int, rows[0])
    require(launches > 0 and (0 < bypassed <= launches if arm == '1' else bypassed == 0),
            'the requested graph family did not execute')
    return dict(captures=routes, launches=launches, bypassed=bypassed)


def inputs(revision):
    base = retained.baseline()
    native, identity = native_build()
    require(native['projection']['base_binary'] == base['binary']
            and native['projection']['base_receipt_sha256'] == base['native_build_sha256']
            and native['driver'] == base['driver'], 'keep the exact tested fallback and runtime')
    pins = continuation.experiment().pins(revision)
    extra = (THIS, build.HERE, 'tools/sycl/check_dflash2_model.py',
             'tools/sycl/engine_once.py', 'tools/sycl/ur_validation.py', 'tools/strata_tokenizer.py')
    for path in extra:
        require((bank.P / path).read_bytes() == validation.git('show', revision + ':' + path),
                'require the committed admission input ' + path)
        pins[path] = bank.sha(bank.P / path)
    cfg = continuation.speed.generation.configuration(base, dict(root=str(ROOT), index=0))
    request = request_ids(Path(cfg['tokenizer']))
    require(request['prompt_tokens'] == PLAN['input'] and request['generated'] == PLAN['output'],
            'unexpected tokenized admission request')
    binary = native['binaries']['strata']
    cases, environments = {}, {}
    for index, arm in enumerate(ORDER):
        path = ROOT / arm
        env = native_environment(base, continuation.curve.environment(base, dict(root=str(path), index=index)))
        require(FLAG not in env and AUDIT not in env, 'unexpected inherited empty-resident option')
        env.update({FLAG: arm, AUDIT: '1', 'STRATA_TRACE': '1', 'LD_DEBUG': 'libs',
                    'UR_ENABLE_LAYERS': 'UR_LAYER_PARAMETER_VALIDATION',
                    'UR_LOG_VALIDATION': f'level:warning;flush:warning;output:file,{path / "validation.log"}'})
        env.pop('UR_LOG_TRACING', None)
        cases[arm] = dict(command=[binary['path'], '--serve', *cfg['args']], root=str(path),
                          environment_sha256=bank.signature(env))
        environments[arm] = env
    return dict(source_commit=revision, source_inputs=bank.signature(pins), binary=binary,
                native_source_commit=build.SOURCE, native_build_sha256=identity, boot=base['boot'], driver=base['driver'],
                plan=PLAN, limits=device.LIMITS, request=request, cases=cases), environments, base


def save(row):
    bank.stage.write(ROOT / 'record.json', row)
    data = bank.previous.read(bank.RESULT)
    data[KEY] = row
    bank.stage.write(bank.RESULT, data)


def run(row, env, base, arm):
    case = row['cases'][arm]
    path = Path(case['root'])
    require(not (path / 'execution.json').exists(), 'require one fresh owned process')
    cursor, = (line.removeprefix('-- cursor: ') for line in subprocess.check_output(
        ['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'], text=True, timeout=15).splitlines()
        if line.startswith('-- cursor: '))
    owner = device.owner_module.Owner(path / 'owned', lambda: bank.stage.write(
        path / 'execution.json', dict(active=bool(owner.active), commands=owner.commands)))
    outcome = dict(arm=arm, host_probe_accepted=False)

    def interact(io, _entry):
        info = {}
        while (line := io.line(600)).startswith('INFO '):
            info.update(field.split('=', 1) for field in line.split()[1:])
        require(line == 'READY 262144 stop' and all(info.get(k) == v for k, v in device.INFO.items())
                and info.get('kv_resident') == '20480', 'unexpected native extent or drafter')
        request = row['request']
        outcome['request'] = device.request(io, request['ids'], request['generated'])
        io.send(b'QUIT\n')
        io.exit(90)

    try:
        entry, _, err = owner.run(arm, case['command'], env, bank.P, interaction=interact, **row['limits'])
        outcome['native_exit_code'] = entry['exit_code']
        require(device.owner_module.closed(entry) and entry['exit_code'] == 0, 'incorrect native exit or teardown')
        text = err.read_text()
        warnings = path / 'validation.log'
        outcome['validation'] = validation.preload_evidence(text, entry['pid'])
        require(outcome['validation']['loader'] == base['native_validation_probe']['loader']['path']
                and (not warnings.exists() or warnings.stat().st_size == 0)
                and not re.search(r'(?m)^strata mtp: .*loaded|UR_RESULT_ERROR_|ZE_RESULT_ERROR_|teardown uncertain', text),
                'unexpected validation, teardown or drafter')
        outcome['providers'] = bank.device.loaded_providers(text, dict(
            environment=env, native_validation_probe=base['native_validation_probe'], runtime_manifest=base['runtime_manifest']))
        require(text.count('strata prefill policy: requested=throughput route=cache-window') == 1
                and text.count('strata DFlash2: eager, ') == 1
                and outcome['request']['generated'] == PLAN['output'] and outcome['request']['accepted'] > 0,
                'unexpected short prefill or speculative work')
        outcome['route'] = capture_routes(text, arm)
        if arm == ORDER[-1]:
            stock = row['outcomes'][ORDER[0]]
            require(outcome['request'] == stock['request']
                    and outcome['route']['launches'] == stock['route']['launches'],
                    'output IDs, draft counters or width-four work changed')
        outcome['host_probe_accepted'] = True
    except Exception as error:
        outcome['error'] = repr(error)
    finally:
        validation.finish(outcome, owner, cursor, row['boot'])
        outcome['passed'] &= outcome.get('driver_after') == row['driver']
        row['outcomes'][arm] = outcome
        complete = outcome['passed'] and arm == ORDER[-1]
        row.update(stage='closed' if complete else 'running' if outcome['passed'] else 'failed',
                   passed=complete, complete=complete, ownership_closed=outcome['ownership_closed'])
        save(row)
    require(outcome['passed'], outcome.get('error', 'empty-resident admission failed'))


def main(action):
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('prepare', *ORDER), 'choose a pinned stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        if action == 'prepare':
            require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'one fresh admission cohort')
            revision = validation.git('rev-parse', 'HEAD').decode().strip()
            row, _, _ = inputs(revision)
            for case in row['cases'].values():
                for name in ('tmp', 'cache'):
                    (Path(case['root']) / name).mkdir(mode=0o700, parents=True)
            save(dict(row, stage='prepared', outcomes={}, passed=False, complete=False, ownership_closed=True, active=False))
        else:
            row = bank.previous.read(ROOT / 'record.json')
            pinned, environments, base = inputs(row['source_commit'])
            require(row == validation.committed(bank.RESULT, (KEY,)) and all(row[k] == v for k, v in pinned.items())
                    and row['ownership_closed'] and not row['active'] and row['stage'] in ('prepared', 'running')
                    and tuple(row['outcomes']) == ORDER[:ORDER.index(action)], 'commit the exact next admission stage')
            run(row, environments[action], base, action)


if __name__ == '__main__':
    main(*sys.argv[1:])
