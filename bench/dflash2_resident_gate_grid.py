"""Compare resident decode Gate/Up grids on captured multi-row group shapes."""

import fcntl
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys

import dflash2_primary_retained as retained
from dflash2_primary_foundation_proof import historical_foundation
from official_model_sources import merge_delta

primary = retained.PRIMARY
bank, builder, require = primary.bank, primary.builder, primary.require
HERE = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_resident_gate_grid_shapes_native_v2'
RESULT_KEY = 'dflash2_resident_gate_grid_shapes_component_v2'
ROOT = bank.B / KEY.replace('_', '-')
SINGLETON_SOURCE = '0cf646c97ab6407941357e0cf418677b9204cd02'
SINGLETON_RESULT = '52bbe459abb39d7b55219f9e26091ddf3a973fc8'
SINGLETON_KEY = 'dflash2_resident_gate_grid_component_v1'
PREVIOUS_SOURCE = '7882d70a4e77ed9da898b4a56665f1eb7bf79fc8'
PREVIOUS_RESULT = '0597a881d4ae706356284cf3bfcc598bed11bb92'
PREVIOUS_KEY = 'dflash2_resident_gate_grid_shapes_component_v1'
PROJECTION = '0ebf5dce18ae166a919cdf5584c936321280476a'
BEFORE = SINGLETON_SOURCE + '^'
SYCL_RULES = 'cmake/sycl_backend.cmake'
COMPILED = ('include/strata/kernels/iq_kernels.hpp', 'src/kernels/sycl/native_mmvq.cpp',
            'src/kernels/native_grouped_parity.cpp')
REQUIRED_INPUTS = (*COMPILED, 'src/kernels/sycl/native_iq_esimd.cpp')
TARGET = 'sycl_native_grouped_parity'
SHAPES = ((2, 1), (2,), (2, 1, 1), (3,), (3, 1), (2, 1, 1, 1),
          (3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1), (4, 4, 4, 3, 3, 3, 3, 1, 1, 1))
SHAPE_IDS = tuple(range(len(SHAPES)))
TAIL_SHAPES = SHAPE_IDS[-2:]
SHAPE_COUNTS = (856, 776, 453, 272, 227, 217, 1, 1)
GRIDS = (2, 4, 8)
ORDER = ((4, 0), (2, 0), (8, 0), (8, 1), (2, 1), (4, 1), (2, 2), (8, 2), (4, 2))
PARITY = ('--check-decode-resident-gate-grid-shapes',)
TIMING = '--time-decode-resident-gate-grid-shapes'
MINIMUM_MS = 100
COMMANDS = (PARITY, *((TIMING, str(g), str(p), str(MINIMUM_MS)) for g, p in ORDER))
PLAN = dict(commands=[list(args) for args in COMMANDS], shapes=[list(s) for s in SHAPES],
            capture_counts=list(SHAPE_COUNTS), window_capture='b28a9372bc1943812a87d170402435cc1c7425f0',
            prior_component=SINGLETON_RESULT, stopped_mixed_comparison=PREVIOUS_RESULT,
            timing_pairs=5, minimum_ms=MINIMUM_MS, calibration_ms=125, max_clock_fraction=0.01,
            metric='Host time to complete all graph replays. The empty batch measures clock and idle-wait overhead.',
            advance='For each grid require exact parity and the bounded median paired ratio below one on the six '
                    'most frequent multi-row shapes, and at most one on the observed 12-group and 27-row tails, '
                    'in all three independent processes. Qualifying grids remain component candidates.',
            retain='One component generation and the validated fallback. Recover the component source and '
                   'recipe and retire its build at its failed gate or comparison closure.')
LIMITS = dict(wall=300, cpu=600, rss_cap=4 << 30, text_cap=20 << 20,
              file_cap=24 << 20, total_cap=64 << 20)
BENCH_MODULES = {Path(module.__file__).resolve().relative_to(bank.P).as_posix()
                 for module in tuple(sys.modules.values()) if getattr(module, '__file__', None)
                 and Path(module.__file__).resolve().parent == bank.P / 'bench'}
CONTROLLERS = (*sorted(BENCH_MODULES | {HERE}), 'bench/sycl', 'tools/sycl', *bank.basis.POLICIES)


def project():
    source = bank.stage.source
    evidence_path = bank.RESULT.relative_to(bank.P).as_posix()
    baseline_fixture = json.loads(subprocess.check_output(
        ['git', 'show', SINGLETON_RESULT + ':' + evidence_path], cwd=bank.P, timeout=30))[SINGLETON_KEY]
    require(baseline_fixture['eligible_grids'] == list(GRIDS) and baseline_fixture['ownership_closed']
            and baseline_fixture['complete'] and baseline_fixture['passed'], 'singleton component is a prerequisite')
    previous = json.loads(subprocess.check_output(
        ['git', 'show', PREVIOUS_RESULT + ':' + evidence_path], cwd=bank.P, timeout=30))[PREVIOUS_KEY]
    require(previous['native_source_commit'] == PREVIOUS_SOURCE and previous['ownership_closed']
            and not previous['complete'] and not previous['passed']
            and previous['plan']['shapes'] == PLAN['shapes'], 'original mixed-row outcome must remain stopped')
    for before in (SINGLETON_SOURCE, PREVIOUS_SOURCE):
        delta = subprocess.check_output(['git', 'diff', '--name-only', before, PROJECTION],
                                        cwd=bank.P, text=True, timeout=30).splitlines()
        require(delta == ['src/kernels/native_grouped_parity.cpp'], 'follow-up must change only the fixture')
    base = bank.previous.read(primary.ROOT / 'record.json')
    reference = retained.baseline()
    native, foundation = historical_foundation(expected=base['foundation'])
    revision = base['native_source_commit']
    files = base['source_files']
    payload = dict(source.blobs(bank.P, revision, files))
    require(bank.stage.hashed(payload) == files, 'recover exact primary sources')
    before = dict(source.blobs(bank.P, BEFORE, COMPILED))
    require(all(payload[p] == before[p] for p in COMPILED), 'fixture preimage differs from primary')
    payload.update(source.blobs(bank.P, PROJECTION, COMPILED))
    original_rule = payload[SYCL_RULES]
    payload[SYCL_RULES] = merge_delta(original_rule, SYCL_RULES, BEFORE, PROJECTION)
    require(merge_delta(payload[SYCL_RULES], SYCL_RULES, PROJECTION, BEFORE) == original_rule,
            'the fixture registration changes another build rule')
    hashes = bank.stage.hashed(payload)
    paths = (*COMPILED, SYCL_RULES)
    require({p for p in hashes if hashes[p] != files[p]} == set(paths), 'fixture projection scope changed')
    old, new = str(primary.ROOT), str(ROOT)
    original = base['recipe']
    recipe = dict(configure=[arg.replace(old, new) for arg in original['configure']],
                  environment={k: v.replace(old, new) for k, v in original['environment'].items()},
                  targets=[*original['targets'], TARGET])
    proof = dict(base_source=revision, base_binary=reference['binary'],
                 base_receipt_sha256=reference['native_build_sha256'],
                 overlays={p: hashes[p] for p in paths}, build_rule_commit=PROJECTION, model_dispatch_changed=False)
    fields = dict(native_source_commit=PROJECTION, source_files=hashes, projection=proof, recipe=recipe,
                  foundation=foundation, external_inputs=native['external_inputs'],
                  build_tools=base['build_tools'], driver=reference['driver'])
    return fields, payload, native


def check(row, committed=True):
    if committed:
        require(bank.basis.validation.committed(bank.RESULT, (KEY,)) == builder.compact(row),
                'commit the exact preceding build stage')
    fields, _, native = project()
    source = bank.stage.source
    controls = source.pin(bank.P, CONTROLLERS)['source_sha256']
    original_controls = bank.stage.hashed(dict(source.blobs(bank.P, row['source_commit'], controls)))
    tree = ROOT / 'source'
    require(all(row[k] == v for k, v in fields.items()) and row['comparison'] == PLAN
            and row['controller_sources'] == controls == original_controls
            and {p.relative_to(tree).as_posix() for p in tree.rglob('*') if p.is_file()} == fields['source_files'].keys()
            and all(bank.sha(tree / p) == h for p, h in fields['source_files'].items())
            and all(bank.sha(p) == h for k in ('build_tools', 'configured_files') for p, h in row.get(k, {}).items())
            and all(bank.sha(Path(dep['root']) / p) == h for dep in native['dependencies']
                    for p, h in dep['source_sha256'].items()), 'frozen build source or platform changed')
    if row['stage'] == 'built':
        actual = row['actual_inputs']
        require(actual['uncovered'] == 0 and not actual['partial_archive_reuse']
                and all(actual['compiled'].get(str(tree / p)) == row['source_files'][p] for p in REQUIRED_INPUTS)
                and all(bank.sha(p) == h for group in bank.previous.ACTUAL for p, h in actual[group].items())
                and set(row['binaries']) == set(row['recipe']['targets'])
                and all(bank.sha(b['path']) == b['sha256'] and Path(b['path']).stat().st_size == b['bytes']
                        for b in row['binaries'].values()), 'actual compiler or final executable evidence differs')
    return native


def save(row):
    if row['stage'] == 'configured':
        build = ROOT / 'build'
        configs = [*(build / name for name in ('CMakeCache.txt', 'build.ninja', 'compile_commands.json')),
                   *sorted((build / 'CMakeFiles').glob('*.ninja'))]
        row['configured_files'] = {str(p): bank.sha(p) for p in configs}
    primary.publish(row)


def prepare():
    require(not ROOT.exists() and KEY not in bank.basis.validation.committed(bank.RESULT)
            and not (bank.B / 'dflash2-resident-gate-grid-shapes-native-v1' / 'build').exists(),
            'close the preceding resident component and keep the validated fallback')
    fields, payload, _ = project()
    control = bank.stage.source.pin(bank.P, CONTROLLERS)
    row = dict(fields, stage='prepared', source_commit=control['revision'], controller_sources=control['source_sha256'],
               comparison=PLAN, active=False, passed=False, complete=False, ownership_closed=True, commands=[])
    ROOT.mkdir(mode=0o700)
    for name in ('owned', 'tmp', 'cache'):
        (ROOT / name).mkdir(mode=0o700)
    for path, raw in payload.items():
        destination = ROOT / 'source' / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
    check(row, committed=False)
    save(row)


def timings(text, expected_grid, expected_process):
    pattern = (r'resident Gate/Up grid: grid=(\d+) process=(\d+) shape=(\d+) pair=(\d+) repeats=(\d+) '
               r'stock_first=([01]) stock_ms=(\d+\.\d+) bounded_ms=(\d+\.\d+) '
               r'overhead_ms=(\d+\.\d+) eligible=1')
    cases = []
    groups = {}
    for line in text.splitlines():
        match = re.fullmatch(pattern, line)
        require(match is not None, 'unexpected or ineligible timing row')
        grid, process, shape, pair, repeats, first = map(int, match.groups()[:6])
        stock, bounded, overhead = map(float, match.groups()[6:])
        duration = min(stock, bounded)
        require((grid, process) == (expected_grid, expected_process)
                and first == int((process + pair) % 2 == 0)
                and repeats in (4, 8, 16, 32, 64, 128)
                and all(map(math.isfinite, (stock, bounded, overhead)))
                and duration >= PLAN['minimum_ms']
                and overhead <= duration * PLAN['max_clock_fraction'] + 0.000001,
                'timing order, duration or overhead differs')
        group = groups.setdefault(str(shape), dict(repeats=repeats, overhead_ms=overhead, stock_ms=[], bounded_ms=[]))
        require(group['repeats'] == repeats and group['overhead_ms'] == overhead and len(group['stock_ms']) == pair,
                'inconsistent batch controls')
        group['stock_ms'].append(stock)
        group['bounded_ms'].append(bounded)
        cases.append((shape, pair))
    require(cases == [(shape, pair) for shape in SHAPE_IDS for pair in range(PLAN['timing_pairs'])],
            'incomplete timing grid')
    return groups


def device_case(row, native, index, args):
    path = ROOT / 'component' / str(index)
    for name in ('tmp', 'cache'):
        (path / name).mkdir(parents=True, mode=0o700)
    probe = native['native_validation_probe']
    warnings = path / 'validation.log'
    env = dict(row['recipe']['environment'], TMPDIR=str(path / 'tmp'), XDG_CACHE_HOME=str(path / 'cache'),
               LD_PRELOAD=probe['library']['path'], LD_DEBUG='libs',
               STRATA_UR_PROBE_EXPECTED_LOADER=probe['loader']['path'],
               UR_ENABLE_LAYERS='UR_LAYER_PARAMETER_VALIDATION',
               UR_LOG_VALIDATION='level:warning;flush:warning;output:file,' + str(warnings))
    if index == 0:
        env['UR_ENABLE_LAYERS'] = 'UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION'
    else:
        env.pop('UR_LOG_TRACING', None)
    require(env['UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD'] == '1' and env['NEOReadDebugKeys'] == '1'
            and env['EnableDirectSubmission'] == env['STRATA_SYCL_VERIFY_NATIVE_CAPTURE'] == '0',
            'required Level Zero safety or graph environment differs')
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    cursor, = (s.removeprefix('-- cursor: ') for s in subprocess.check_output(
        ['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'],
        text=True, timeout=15).splitlines() if s.startswith('-- cursor: '))
    binary = row['binaries'][TARGET]
    require(bank.sha(binary['path']) == binary['sha256'], 'fixture changed before launch')
    owner = builder.ownership.Owner(path / 'owned', lambda: bank.stage.write(path / 'ownership.json', owner.commands))
    result = dict(index=index, args=args, environment_sha256=bank.signature(env))
    try:
        entry, out, err = owner.run('fixture', (binary['path'], *args), env, bank.P, **LIMITS)
        result['exit_code'] = entry['exit_code']
        output = out.read_text().strip()
        if index > 0 and entry['exit_code'] != 0 and output:
            line = output.rsplit('\n', 1)[-1]
            if len(line) <= 256 and line.startswith('resident Gate/Up grid: ') and line.endswith(' eligible=0'):
                result['rejected_timing_row'] = line
        require(builder.ownership.closed(entry) and entry['exit_code'] == 0, 'fixture failed')
        errors = err.read_text()
        result['validation'] = bank.basis.validation.preload_evidence(errors, entry['pid'])
        require(result['validation']['loader'] == probe['loader']['path']
                and (not warnings.exists() or warnings.stat().st_size == 0), 'loader or validation warning')
        result['providers'] = bank.device.loaded_providers(errors,
            dict(environment=env, native_validation_probe=probe, runtime_manifest=row['foundation']['runtime_manifest']))
        result['identity'], = (v for v in entry['owners'] if v['pid'] == entry['pid'])
        if index == 0:
            require('urEnqueue' in errors and output.splitlines() == [
                'resident Gate/Up grid: 54 eager exact comparisons passed',
                'resident Gate/Up grid: 24 replay exact comparisons passed'],
                'bitwise parity or trace incomplete')
            result['cases'] = dict(eager=54, replay=24)
        else:
            grid, process, minimum = (int(v) for v in args[1:])
            require(minimum == MINIMUM_MS, 'timing command does not match its floor')
            result.update(grid=grid, process=process, paired_samples=timings(output, grid, process))
        result['host_probe_accepted'] = True
    except Exception as error:
        result['error'] = repr(error)
    finally:
        bank.basis.validation.finish(result, owner, cursor, boot)
        result['passed'] &= result.get('driver_after') == row['driver']
    return result


def component():
    row = bank.previous.read(ROOT / 'record.json')
    native = check(row)
    require(row['stage'] == 'built' and row['passed'] and row['complete'] and row['ownership_closed']
            and not row['active'] and not (ROOT / 'component').exists()
            and RESULT_KEY not in bank.basis.validation.committed(bank.RESULT), 'require one fresh fixture comparison')
    outcome = dict(source_commit=row['source_commit'], native_source_commit=PROJECTION,
                   build_sha256=bank.signature(builder.compact(row)), binary=row['binaries'][TARGET],
                   plan=PLAN, processes=[], complete=False, passed=False, advance_to_model=False)
    try:
        for index, args in enumerate(COMMANDS):
            bank.builder.guards.no_model_owners([])
            experiment = device_case(row, native, index, args)
            outcome['processes'].append(experiment)
            require(experiment['passed'], f'component process {index} did not pass')
        require(len({(process['identity']['pid'], process['identity']['start_ticks'])
                     for process in outcome['processes']}) == len(COMMANDS), 'independent processes required')
        ratios = {}
        eligible_grids = []
        for grid in GRIDS:
            processes = sorted((p for p in outcome['processes'][1:] if p['grid'] == grid), key=lambda p: p['process'])
            require([p['process'] for p in processes] == [0, 1, 2], 'independent grid processes required')
            per_hit = {}
            for shape in SHAPE_IDS:
                key = str(shape)
                samples = [p['paired_samples'][key] for p in processes]
                per_hit[key] = [statistics.median(b / a for a, b in zip(s['stock_ms'], s['bounded_ms'], strict=True))
                                for s in samples]
            ratios[str(grid)] = per_hit
            if all(r <= 1 if int(shape) in TAIL_SHAPES else r < 1
                   for shape, values in per_hit.items() for r in values):
                eligible_grids.append(grid)
        outcome.update(complete=True, passed=True, ratios=ratios, eligible_grids=eligible_grids,
                       advance_to_model=bool(eligible_grids))
    except BaseException as error:
        outcome.update(error=repr(error))
        raise
    finally:
        outcome['ownership_closed'] = all(p['ownership_closed'] for p in outcome['processes'])
        data = bank.previous.read(bank.RESULT)
        data[RESULT_KEY] = outcome
        bank.stage.write(bank.RESULT, data)


def main(action):
    require(sys.executable == bank.basis.reference.model.PYTHON
            and action in ('prepare', 'configure', 'compile', 'component'), 'select one stage with the pinned interpreter')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        builder.ROOT, builder.KEY, builder.check, builder.save = ROOT, KEY, check, save
        if action == 'prepare':
            prepare()
        elif action == 'component':
            component()
        else:
            row = bank.previous.read(ROOT / 'record.json')
            builder.TARGETS = row['recipe']['targets']
            builder.execute(action)


if __name__ == '__main__':
    main(*sys.argv[1:])
