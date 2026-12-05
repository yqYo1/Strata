"""Check the host planner and the Q8 fixture linked to the serving engine's archive."""

import fcntl
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_q8_value_build as build
import prefill_qsa_groups as fixture


bank, require = build.bank, build.require
KEY = 'dflash2_prefill_q8_value_checks_v2'
SETUP_FAILURE = 'd7999add1e5091acb9a1aa5212071cb88fde689c'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
FIXTURE_CONTROLLER = Path(fixture.__file__).resolve().relative_to(bank.P).as_posix()
ORDER = ('host', 'smoke', 'boundary')


def basis(*, historical=False):
    native = bank.previous.read(build.ROOT / 'record.json')
    require(native['stage'] == 'built' and native['passed'] and native['complete']
            and not native['active'] and native['ownership_closed'], 'require the whole-engine build')
    build.check(native, historical=historical)
    reference = build.foundation.retained.baseline()
    require(native['driver'] == reference['driver'], 'require the qualified Arc runtime')
    return native, reference


def plan(native, reference, revision, *, historical=False):
    paths = (THIS, build.THIS, FIXTURE_CONTROLLER, 'tools/sycl')
    if historical:
        hashes = bank.stage.hashed(build.historical_sources(revision, paths))
        controls = hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    else:
        pin = build.source.pin(bank.P, paths)
        hashes = pin['source_sha256']
        require(bank.stage.hashed(dict(build.source.blobs(bank.P, revision, hashes))) == hashes,
                'commit the same-build fixture controls')
        controls = pin['aggregate_sha256']
    return dict(controller_commit=revision, controls=controls,
                previous_setup_failure=SETUP_FAILURE,
                native_source_commit=native['native_source_commit'],
                native_build_sha256=bank.signature(build.builder.compact(native)),
                reference_environment_sha256=bank.signature(reference['environment_template']),
                native_validation_probe=reference['native_validation_probe'],
                order=list(ORDER),
                commands={stage: [native['binaries'][target]['path'], *args]
                          for stage, target, args in (
                              ('host', build.HOST, ()),
                              ('smoke', build.FIXTURE, ('--smoke',)),
                              ('boundary', build.FIXTURE, ('--boundary',)))})


def save(row):
    bank.stage.write(ROOT / 'record.json', row)
    results = bank.previous.read(bank.RESULT)
    results[KEY] = row
    bank.stage.write(bank.RESULT, results)


def check_host(result, argv, native):
    directory = ROOT / 'host'
    directory.mkdir(mode=0o700)
    owner = build.builder.ownership.Owner(directory / 'owned', lambda: bank.stage.write(
        directory / 'execution.json', owner.commands))
    try:
        command, stdout, stderr = owner.run('host', argv, native['recipe']['environment'],
                                           bank.P, **bank.device.HOST)
        require(build.builder.ownership.closed(command) and command['exit_code'] == 0
                and not stderr.read_text()
                and stdout.read_text().splitlines() == ['layer-major host arithmetic/order/lease fixtures PASS (no kernels)'],
                'the whole-engine host planner test failed')
        result.update(passed=True, native_exit_code=0, crossover_plan_checked=True)
    finally:
        result['ownership_closed'] = owner.active is None and all(
            build.builder.ownership.closed(command) for command in owner.commands)


def execute(action):
    native, reference = basis()
    if action == 'prepare':
        require(not ROOT.exists() and KEY not in build.validation.committed(bank.RESULT),
                'inspect the prior same-library layout check')
        revision = build.source.git(bank.P, 'rev-parse', 'HEAD').decode().strip()
        row = dict(plan=plan(native, reference, revision), results=[], complete=False,
                   ownership_closed=True, passed=False)
        ROOT.mkdir(mode=0o700)
        save(row)
        return
    row = bank.previous.read(ROOT / 'record.json')
    require(build.validation.committed(bank.RESULT, (KEY,)) == row
            and row['plan'] == plan(native, reference, row['plan']['controller_commit'])
            and tuple(r['stage'] for r in row['results']) == ORDER[:ORDER.index(action)]
            and all(r['passed'] and r['ownership_closed'] for r in row['results']),
            'commit the exact preceding same-library check')
    result = dict(stage=action, passed=False, ownership_closed=True)
    try:
        argv = row['plan']['commands'][action]
        if action == 'host':
            check_host(result, argv, native)
        else:
            fixture.measure_fixture(action, argv[1:], native['binaries'][build.FIXTURE], native,
                                    reference, result, ROOT, lambda text: fixture.value_samples(text, action))
            require(result['passed'], 'the Arc fixture failed its layout or owner checks')
    except BaseException as error:
        result['error'] = repr(error)
        raise
    finally:
        row['results'].append(result)
        row['ownership_closed'] = result['ownership_closed']
        row['complete'] = action == ORDER[-1] and result['passed'] and result['ownership_closed']
        row['passed'] = row['complete']
        save(row)


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('prepare', *ORDER),
            'select the pinned fixture stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build.builder.guards.no_model_owners([])
        execute(action)
