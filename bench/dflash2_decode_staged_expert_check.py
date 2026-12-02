"""Qualify the same-build sparse staged expert fixture with bounded UR tracing."""

import fcntl
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
import dflash2_decode_staged_expert_build as build
import dflash2_primary_checks as fixtures
from run_q6_columns import validation_log


bank, builder, source, validation, require = build.bank, build.builder, build.source, build.validation, build.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_staged_expert_check_v1'
ROOT = bank.B / KEY.replace('_', '-')
MODE = '--arena-staged-tail'
PREFIX = 'arena_staged_tail gu='
CASES = tuple(f'{PREFIX}{gu} down=20 window=4 first_entry={40 - rows} rows={rows} capacity=40 '
              'separate_projection=PASS finite=PASS payload=PASS guards=PASS'
              for gu in (18, 21) for rows in (2, 3))
SUMMARY = 'arena_staged_tail_fixture cases=4 status=PASS'


def inputs(revision):
    built = bank.previous.read(build.ROOT / 'record.json')
    require(build.legacy.retained.closed(built, 'built'), 'finish the exact staging build first')
    original = build.check(built)
    envelope = fixtures.parameters(built, original['native_validation_probe'])
    env = dict(envelope['environment'], TMPDIR=str(ROOT / 'tmp'), XDG_CACHE_HOME=str(ROOT / 'cache'),
               UR_LOG_VALIDATION=f'level:warning;flush:warning;output:file,{ROOT / "validation.log"}')
    pins = source.pin(bank.P, (THIS, build.THIS, fixtures.THIS, 'tools/sycl/run_q6_columns.py',
                              'tools/sycl/prefill_window_device.py', *bank.basis.POLICIES))['source_sha256']
    require(bank.stage.hashed(dict(source.blobs(bank.P, revision, pins))) == pins,
            'commit the exact fixture and provider readers')
    binary = built['binaries'][build.FIXTURE]
    fields = {key: envelope[key] for key in ('build_sha256', 'native_source_commit', 'runtime_manifest',
                                            'native_validation_probe', 'boot', 'driver')}
    fields.update(source_commit=revision, controller_sha256=bank.signature(pins), binary=binary,
                  argv=[binary['path'], MODE], environment_sha256=bank.signature(env),
                  expected_cases=list(CASES), budget=bank.device.SMALL,
                  scope='Check sparse grouped projections, invalid rows and DMA guards with the verifier '
                        'copy stream API, GPU Q8_1 and synthetic activations.')
    return fields, env


def save(row):
    bank.stage.write(ROOT / 'record.json', row)
    result = bank.previous.read(bank.RESULT)
    result[KEY] = row
    bank.stage.write(bank.RESULT, result)


def prepare():
    require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'inspect any existing check first')
    revision = validation.git('rev-parse', 'HEAD').decode().strip()
    fields, _ = inputs(revision)
    ROOT.mkdir(mode=0o700)
    for name in ('tmp', 'cache'):
        (ROOT / name).mkdir(mode=0o700)
    save(dict(fields, stage='prepared', passed=False, complete=False, ownership_closed=True, active=False))


def run():
    row = bank.previous.read(ROOT / 'record.json')
    receipt = ROOT / 'execution.json'
    require(row == validation.committed(bank.RESULT, (KEY,)) and row['stage'] == 'prepared'
            and row['ownership_closed'] and not row['active'] and not receipt.exists(),
            'commit the exact prepared check and require a fresh owner')
    fields, env = inputs(row['source_commit'])
    require(all(row[key] == value for key, value in fields.items())
            and bank.sha(row['binary']['path']) == row['binary']['sha256'], 'the frozen fixture or executable changed')
    cursor, = [line.removeprefix('-- cursor: ') for line in subprocess.check_output(
        ['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'], text=True, timeout=15).splitlines()
        if line.startswith('-- cursor: ')]
    owner = builder.ownership.Owner(ROOT / 'owned', lambda: bank.stage.write(
        receipt, dict(active=owner.active is not None, commands=owner.commands)))
    outcome = dict(host_probe_accepted=False)
    try:
        entry, out, err = owner.run('staged-expert', row['argv'], env, bank.P, **row['budget'])
        outcome['native_exit_code'] = entry['exit_code']
        require(builder.ownership.closed(entry) and entry['exit_code'] == 0, 'fixture did not exit normally')
        lines = out.read_text().splitlines()
        cases = [line for line in lines if line.startswith(PREFIX)]
        require(cases == row['expected_cases'] and lines.count(SUMMARY) == 1, 'incomplete sparse expert coverage')
        trace, warnings = err.read_text(), ROOT / 'validation.log'
        require('urEnqueueUSMMemcpy' in trace and 'urEnqueueKernelLaunch' in trace
                and (not warnings.exists() or warnings.stat().st_size == 0), 'missing GPU trace or validation warnings')
        outcome['validation'] = validation_log(trace, entry['pid'],
                                               row['native_validation_probe']['loader']['path'], traced=True)
        outcome['providers'] = bank.device.loaded_providers(trace, dict(row, environment=env))
        outcome['cases'] = len(cases)
        outcome['host_probe_accepted'] = True
    except Exception as error:
        outcome['error'] = str(error)
    finally:
        validation.finish(outcome, owner, cursor, row['boot'])
        passed = outcome['passed'] and outcome.get('driver_after') == row['driver']
        row.update(stage='closed' if passed else 'failed', passed=passed, complete=passed,
                   ownership_closed=outcome['ownership_closed'], active=owner.active is not None, outcome=outcome)
        save(row)
    require(passed, outcome.get('error', 'the fixture or final platform check failed'))
    print(SUMMARY)


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('prepare', 'run'),
            'use the pinned interpreter and one fixture stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        prepare() if action == 'prepare' else run()
