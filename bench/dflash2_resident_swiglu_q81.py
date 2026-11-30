"""Build and compare the resident T4 epilogue without changing model dispatch."""

import fcntl
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys

import dflash2_primary_retained as retained
from dflash2_primary_foundation_proof import historical_foundation
import dflash2_seeded_qsa_pair_build as sealed
from official_model_sources import merge_delta

primary = retained.PRIMARY
bank, builder, require = primary.bank, primary.builder, primary.require
HERE = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_resident_swiglu_q81_native_v1'
RESULT_KEY = 'dflash2_resident_swiglu_q81_component_v1'
ROOT = bank.B / KEY.replace('_', '-')
PROJECTION = 'c9f371f71d7bdcd614b3988ca0e5f3ed70c03687'
REGISTER = 'd7830d7450321f4b7169704ce47ba4946a599b07'
BEFORE = '931a9a9ec'
SYCL_RULES = 'cmake/sycl_backend.cmake'
COMPILED = ('include/strata/kernels/iq_kernels.hpp', 'src/kernels/sycl/native_mmvq.cpp',
            'src/kernels/native_grouped_parity.cpp')
TARGET = 'sycl_native_grouped_parity'
HITS = (0, 1, 2, 3, 4, 5, 10)
EAGER = ('--decode-swiglu-q81',)
GRAPH = ('--decode-swiglu-q81-graph',)
COMMANDS = (EAGER, GRAPH, *(GRAPH + (str(i),) for i in range(3)))
PLAN = dict(commands=[list(args) for args in COMMANDS], hits=list(HITS), timing_pairs=5, minimum_ms=10,
            max_clock_fraction=0.01,
            metric='Host time until all graph replays finish. The empty measurement covers the host clock and idle wait.',
            advance='All parity and safety checks pass. In each of three processes, the fused median '
                    'must beat the separate median at 1, 2, 3, 4, 5 and 10 hits and preserve the zero-hit median.',
            retain='One candidate generation for this comparison. Preserve the validated fallback. '
                   'Reconstruct and retire the component generation at its first failed gate or closure.')
LIMITS = dict(wall=300, cpu=600, rss_cap=4 << 30, text_cap=20 << 20,
              file_cap=24 << 20, total_cap=64 << 20)
BENCH_MODULES = {Path(module.__file__).resolve().relative_to(bank.P).as_posix()
                 for module in tuple(sys.modules.values()) if getattr(module, '__file__', None)
                 and Path(module.__file__).resolve().parent == bank.P / 'bench'}
CONTROLLERS = (*sorted(BENCH_MODULES | {HERE}), 'bench/sycl', 'tools/sycl', *bank.basis.POLICIES)


def project():
    base = bank.previous.read(primary.ROOT / 'record.json')
    reference = retained.baseline()
    native, foundation = historical_foundation(expected=base['foundation'])
    revision = base['native_source_commit']
    files = base['source_files']
    source = bank.stage.source
    payload = dict(source.blobs(bank.P, revision, files))
    require(bank.stage.hashed(payload) == files, 'recover exact primary sources')
    before = dict(source.blobs(bank.P, BEFORE, COMPILED))
    require(all(payload[p] == before[p] for p in COMPILED), 'fixture preimage differs from primary')
    payload.update(source.blobs(bank.P, PROJECTION, COMPILED))
    original_rule = payload[SYCL_RULES]
    payload[SYCL_RULES] = merge_delta(original_rule, SYCL_RULES, REGISTER + '^', REGISTER)
    require(merge_delta(payload[SYCL_RULES], SYCL_RULES, REGISTER, REGISTER + '^') == original_rule,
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
                 overlays={p: hashes[p] for p in paths}, build_rule_commit=REGISTER, model_dispatch_changed=False)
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
                and all(actual['compiled'].get(str(tree / p)) == row['source_files'][p] for p in COMPILED)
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
            and all(not (sealed.root(arm) / 'build').exists() for arm in sealed.ARMS),
            'close and retire the sealed agent comparison builds before preparing this generation')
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


def timings(text, index):
    pattern = (r'decode SwiGLU/Q8_1 timing: process=(\d+) hits=(\d+) pair=(\d+) repeats=(\d+) '
               r'reference_first=([01]) separate_ms=(\d+\.\d+) fused_ms=(\d+\.\d+) '
               r'overhead_ms=(\d+\.\d+) eligible=1')
    rows = []
    for line in text.splitlines():
        match = re.fullmatch(pattern, line)
        require(match is not None, 'unexpected or ineligible timing row')
        process, hits, pair, repeats, first = map(int, match.groups()[:5])
        separate, fused, overhead = map(float, match.groups()[5:])
        require(process == index and first == int((index + pair) % 2 == 0)
                and repeats in (4, 8, 16, 32, 64, 128)
                and all(map(math.isfinite, (separate, fused, overhead)))
                and min(separate, fused) >= PLAN['minimum_ms']
                and overhead <= min(separate, fused) * PLAN['max_clock_fraction'] + 0.000001,
                'timing order, duration or overhead differs')
        rows.append(dict(hits=hits, pair=pair, repeats=repeats, separate_ms=separate,
                         fused_ms=fused, overhead_ms=overhead))
    require([(r['hits'], r['pair']) for r in rows] ==
            [(h, p) for h in HITS for p in range(PLAN['timing_pairs'])]
            and all(len({r['repeats'] for r in rows if r['hits'] == h}) == 1 for h in HITS),
            'incomplete timing or changed repeat count')
    return rows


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
        require(builder.ownership.closed(entry) and entry['exit_code'] == 0, 'fixture failed')
        output, errors = out.read_text().strip(), err.read_text()
        result['validation'] = bank.basis.validation.preload_evidence(errors, entry['pid'])
        require(result['validation']['loader'] == probe['loader']['path']
                and (not warnings.exists() or warnings.stat().st_size == 0), 'loader or validation warning')
        result['providers'] = bank.device.loaded_providers(errors,
            dict(environment=env, native_validation_probe=probe, runtime_manifest=row['foundation']['runtime_manifest']))
        result['identity'], = (v for v in entry['owners'] if v['pid'] == entry['pid'])
        if index == 0:
            require('urEnqueue' in errors and output == 'decode SwiGLU/Q8_1: 133 cases, 0 failures',
                    'eager bitwise cases or trace incomplete')
            result['cases'] = 133
        elif index == 1:
            require(output.splitlines() == [f'decode SwiGLU/Q8_1 graph parity: hits={h} passed=1' for h in HITS],
                    'graph parity coverage incomplete')
            result['cases'] = len(HITS)
        else:
            result['samples'] = timings(output, index - 2)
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
        ratios = {str(h): [statistics.median(v['fused_ms'] / v['separate_ms']
                   for v in process['samples'] if v['hits'] == h) for process in outcome['processes'][2:]]
                  for h in HITS}
        outcome.update(complete=True, passed=True, ratios=ratios,
                       advance_to_model=all(r <= 1 if h == '0' else r < 1 for h, rr in ratios.items() for r in rr))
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
