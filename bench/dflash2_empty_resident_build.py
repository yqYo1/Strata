"""Rebuild the retained DFlash2 engine with the isolated empty-resident trial."""

import fcntl
from pathlib import Path
import subprocess
import sys

import dflash2_primary_checks as fixtures
import dflash2_primary_retained as retained
from dflash2_primary_foundation_proof import historical_foundation

primary = retained.PRIMARY
bank, builder, require = primary.bank, primary.builder, primary.require
KEY = 'dflash2_empty_resident_native_v1'
CHECKS_KEY = 'dflash2_empty_resident_checks_v1'
ROOT = bank.B / KEY.replace('_', '-')
HERE = Path(__file__).resolve().relative_to(bank.P).as_posix()
BASE = '968e71988953dca3d98037d3b3fec9f903bdfd6f'
SOURCE = '1fbd9f25082491508f4e487f81b2c16dcc5027fd'
COMPILED = (
    'include/strata/core/verify.hpp',
    'include/strata/core/verify_window_policy.hpp',
    'src/core/verify.cpp',
    'tests/core/verify_window_policy_test.cpp',
    'tests/sycl/verifier_retirement.cpp',
)
HOST = 'sycl_verify_window_policy_test'
DEVICE = 'sycl_verifier_retirement_test'
PRIOR_BUILD = bank.B / 'dflash2-resident-gate-grid-model-native-v1' / 'build'
CONTROLLERS = (*sorted({HERE} | {
    module_path.relative_to(bank.P).as_posix()
    for module in tuple(sys.modules.values()) if getattr(module, '__file__', None)
    for module_path in (Path(module.__file__).resolve(),)
    if module_path.parent == bank.P / 'bench'
}), 'bench/sycl', 'tools/sycl', *bank.basis.POLICIES)
PLAN = dict(
    source=SOURCE, fallback=BASE, startup_setting='STRATA_SYCL_DFLASH2_EMPTY_RESIDENT',
    initial_checks={
        HOST: [],
        DEVICE: ['--empty-resident'],
    },
    fixture_budgets={HOST: bank.device.HOST, DEVICE: bank.device.SMALL},
    scope='The only inference change is the alternate graph for a published empty plan, on the '
          'unsplit width-four DFlash2 decode path at IQ2_S/IQ4_NL and 2560 by 640.',
    control='Selector 0 on the same candidate executable. Stock groups outside empty plans in both arms.',
    next_gate='After host and traced real-queue ordering checks, require a separately pinned short real-model '
              'parity and capture-allocation check. Use STRATA_SYCL_DFLASH2_EMPTY_RESIDENT_AUDIT=1 in both '
              'admission arms to verify the executed graph bypass count. Predeclare how the timing plan '
              'will verify actual dispatch and bound any observer overhead.',
    retention='One validated fallback and this build after the completed grid generation is retired.',
)


def project():
    reference = retained.baseline()
    base = bank.previous.read(primary.ROOT / 'record.json')
    native, foundation = historical_foundation(expected=base['foundation'])
    require(base['native_source_commit'] == reference['native_source_commit'] == BASE,
            'preserve the validated primary base')
    require(subprocess.check_output(['git', 'rev-parse', SOURCE + '^'], cwd=bank.P, text=True,
                                    timeout=30).strip() == BASE, 'unexpected trial source parent')
    original_files = base['source_files']
    source = bank.stage.source
    payload = dict(source.blobs(bank.P, SOURCE, original_files))
    files = bank.stage.hashed(payload)
    require({p for p in files if files[p] != original_files[p]} == set(COMPILED),
            'the trial source differs outside the selected verifier and fixtures')
    diff = subprocess.check_output(['git', 'diff', '--name-only', BASE, SOURCE],
                                   cwd=bank.P, text=True, timeout=30).splitlines()
    require(set(diff) == set(COMPILED), 'the trial adds or removes an untracked source input')
    old, new = str(primary.ROOT), str(ROOT)
    recipe = base['recipe']
    fields = dict(
        native_source_commit=SOURCE, source_files=files, foundation=foundation,
        external_inputs=native['external_inputs'], build_tools=base['build_tools'], driver=reference['driver'],
        projection=dict(base_source=BASE, base_binary=reference['binary'],
                        base_receipt_sha256=reference['native_build_sha256'],
                        overlays={p: files[p] for p in COMPILED}),
        recipe=dict(configure=[arg.replace(old, new) for arg in recipe['configure']],
                    environment={k: v.replace(old, new) for k, v in recipe['environment'].items()},
                    targets=[*recipe['targets'], HOST, DEVICE]),
    )
    return fields, payload, native


def check(row, committed=True):
    if committed:
        require(bank.basis.validation.committed(bank.RESULT, (KEY,)) == builder.compact(row),
                'commit the exact preceding build stage')
    fields, _, native = project()
    source = bank.stage.source
    current = source.pin(bank.P, CONTROLLERS)['source_sha256']
    original = bank.stage.hashed(dict(source.blobs(bank.P, row['source_commit'], current)))
    tree = ROOT / 'source'
    require(row['controller_sources'] == current == original and row['comparison'] == PLAN
            and all(row[k] == v for k, v in fields.items())
            and {p.relative_to(tree).as_posix() for p in tree.rglob('*') if p.is_file()} == fields['source_files'].keys()
            and all(bank.sha(tree / p) == h for p, h in fields['source_files'].items())
            and all(bank.sha(p) == h for k in ('build_tools', 'configured_files') for p, h in row.get(k, {}).items())
            and all(bank.sha(Path(dep['root']) / p) == h for dep in native['dependencies']
                    for p, h in dep['source_sha256'].items()), 'frozen build source or platform changed')
    if row['stage'] == 'built':
        actual = row['actual_inputs']
        require(not actual['partial_archive_reuse'] and actual['uncovered'] == 0
                and all(actual['compiled'].get(str(tree / p)) == row['source_files'][p] for p in COMPILED)
                and all(bank.sha(p) == h for group in bank.previous.ACTUAL for p, h in actual[group].items())
                and set(row['binaries']) == set(fields['recipe']['targets'])
                and all(bank.sha(b['path']) == b['sha256'] and Path(b['path']).stat().st_size == b['bytes']
                        for b in row['binaries'].values()), 'require coherent objects and actual fixture identities')
    return native


def save(row):
    if row['stage'] == 'configured':
        build = ROOT / 'build'
        paths = [*(build / n for n in ('CMakeCache.txt', 'build.ninja', 'compile_commands.json')),
                 *sorted((build / 'CMakeFiles').glob('*.ninja'))]
        row['configured_files'] = {str(p): bank.sha(p) for p in paths}
    primary.publish(row)


def prepare():
    require(not ROOT.exists() and KEY not in bank.basis.validation.committed(bank.RESULT)
            and not PRIOR_BUILD.exists(), 'retire the grid comparison build before preparing another generation')
    fields, payload, _ = project()
    controllers = bank.stage.source.pin(bank.P, CONTROLLERS)
    row = dict(fields, stage='prepared', source_commit=controllers['revision'],
               controller_sources=controllers['source_sha256'], comparison=PLAN,
               active=False, passed=False, complete=False, ownership_closed=True, commands=[])
    ROOT.mkdir(mode=0o700)
    for name in ('owned', 'tmp', 'cache'):
        (ROOT / name).mkdir(mode=0o700)
    for name, data in payload.items():
        path = ROOT / 'source' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    check(row, committed=False)
    save(row)


def verify_fixtures(row):
    native = check(row)
    require(retained.closed(row, 'built') and CHECKS_KEY not in bank.basis.validation.committed(bank.RESULT)
            and not (ROOT / 'fixtures').exists(), 'require a closed build and a fresh fixture run')
    probe = native['native_validation_probe']
    envelope = fixtures.parameters(row, probe)
    boot, driver = envelope['boot'], envelope['driver']
    outcome = dict(native_source_commit=SOURCE, build_sha256=bank.signature(builder.compact(row)),
                   fixtures=[], complete=False, passed=False, ownership_closed=True)
    try:
        for name, args in PLAN['initial_checks'].items():
            builder.guards.no_model_owners([])
            path = ROOT / 'fixtures' / name
            for child in ('tmp', 'cache'):
                (path / child).mkdir(mode=0o700, parents=True)
            cursor, = [line.removeprefix('-- cursor: ') for line in subprocess.check_output(
                ['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'],
                text=True, timeout=15).splitlines() if line.startswith('-- cursor: ')]
            env = dict(row['recipe']['environment'] if name == HOST else envelope['environment'],
                       TMPDIR=str(path / 'tmp'), XDG_CACHE_HOME=str(path / 'cache'))
            warnings = path / 'validation.log'
            if name == DEVICE:
                env['UR_LOG_VALIDATION'] = 'level:warning;flush:warning;output:file,' + str(warnings)
            binary = row['binaries'][name]
            require(bank.sha(binary['path']) == binary['sha256']
                    and Path(binary['path']).stat().st_size == binary['bytes'], 'fixture executable changed')
            owner = builder.ownership.Owner(path / 'owned', lambda: bank.stage.write(
                path / 'execution.json', dict(commands=owner.commands)))
            case = dict(name=name, args=args, binary=binary, environment_sha256=bank.signature(env))
            outcome['fixtures'].append(case)
            try:
                entry, out, err = owner.run(name, (binary['path'], *args), env, bank.P, **PLAN['fixture_budgets'][name])
                case['exit_code'] = entry['exit_code']
                require(builder.ownership.closed(entry) and entry['exit_code'] == 0, name + ' did not close normally')
                stdout = out.read_text().splitlines()
                if name == HOST:
                    require(len(stdout) == 1 and stdout[0].startswith('verify-window-policy: passed '),
                            'host graph policy check is incomplete')
                else:
                    trace = err.read_text()
                    evidence = bank.basis.validation.preload_evidence(trace, entry['pid'])
                    require(evidence['loader'] == probe['loader']['path'] and 'urEnqueueKernelLaunch' in trace
                            and (not warnings.exists() or warnings.stat().st_size == 0)
                            and stdout == ['empty_resident_fixture_status=PASS replays=10 captures=4 retire_recapture=1'],
                            'required replay, validation or retirement evidence is missing')
                    bank.device.diagnostics.diagnostics(trace, entry['pid'])
                    case['providers'] = bank.device.loaded_providers(trace, dict(envelope, environment=env))
                    case['validation'] = evidence
                case['coverage'] = stdout[0]
                case['host_probe_accepted'] = True
            except Exception as error:
                case['error'] = str(error)
            finally:
                bank.basis.validation.finish(case, owner, cursor, boot)
            require(case['passed'] and case['driver_after'] == driver,
                    case.get('error', name + ' validation, owner, or driver check failed'))
        outcome.update(complete=True, passed=True)
    except BaseException as error:
        outcome['error'] = str(error)
        raise
    finally:
        outcome['ownership_closed'] = all(c['ownership_closed'] for c in outcome['fixtures'])
        bank.stage.write(ROOT / 'fixtures.json', outcome)
        evidence = bank.previous.read(bank.RESULT)
        evidence[CHECKS_KEY] = outcome
        bank.stage.write(bank.RESULT, evidence)


def main(action):
    require(action in ('prepare', 'configure', 'compile', 'fixtures')
            and sys.executable == bank.basis.reference.model.PYTHON,
            'choose a build stage with the pinned interpreter')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        builder.ROOT, builder.KEY = ROOT, KEY
        builder.check, builder.save = check, save
        if action == 'prepare':
            prepare()
        elif action == 'fixtures':
            verify_fixtures(bank.previous.read(ROOT / 'record.json'))
        else:
            builder.TARGETS = bank.previous.read(ROOT / 'record.json')['recipe']['targets']
            builder.execute(action)


if __name__ == '__main__':
    main(*sys.argv[1:])
