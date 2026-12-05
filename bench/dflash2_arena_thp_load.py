"""Check private full-size expert-arena backing using its production host loader."""

import fcntl
import json
import math
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import build_engine as source
import check_qsa16_stream as build
from dflash2_primary_foundation_proof import historical_foundation
import measurement_guards as guards
import measurement_owner as owned


P, B = build.P, build.B
ROOT = B / 'dflash2-arena-thp-load-v2'
SEED = B / 'dflash2-decode-kv-compact-native-v3/record.json'
MODEL = B / 'dflash2-decode-kv-compact-width2-speed-v3/record.json'
RESULT = P / 'bench/results/2026-10-15-pr6-recovery-audit/cpu-full-arena-thp-current.json'
THIS = Path(__file__).resolve().relative_to(P).as_posix()
TARGET = 'file_expert_source_test'
ARENA_BYTES = 50_292_326_400
MIN_AVAILABLE = 64 << 30
ORDER = ('0', '1')
PRIOR_FAILURE = '613b470b1'
DUAL_TARGET = {'src/kernels/sycl/qsa_bf16_prefix.cpp':
               ('strata_kernels', 'strata_qsa_prefill_prefix_aot')}
require, sha = guards.require, source.digest


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def compact(row):
    public = {k: v for k, v in row.items()
              if k not in ('project', 'dependencies', 'configured_files', 'generated_inputs',
                           'planned_compilation', 'planned_translation_units', 'commands')}
    public['project'] = {k: v for k, v in row['project'].items() if k != 'source_sha256'}
    public['dependencies'] = [{k: v for k, v in item.items() if k != 'source_sha256'}
                              for item in row['dependencies']]
    public['commands'] = [{k: item.get(k) for k in ('label', 'exit_code', 'error', 'session_empty')}
                          for item in row['commands']]
    return public


def save(row):
    write(ROOT / 'record.json', row)
    write(RESULT, compact(row))


def identity(path):
    s = path.stat()
    return dict(realpath=str(path.resolve()), dev=s.st_dev, ino=s.st_ino, bytes=s.st_size,
                mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns)


def model_assets():
    model = read(MODEL)
    control = model['processes'][0]
    require(control['passed'] and control['complete'] and control['ownership_closed'],
            'require the retained matched 33K control')
    suffixes = ('00001-of-00002.gguf', '00002-of-00002.gguf', 'native_experts.txt')
    assets = {p: a for p, a in model['model_assets'].items() if p.endswith(suffixes)}
    require(len(assets) == 3 and all(identity(Path(p)) == a['identity'] for p, a in assets.items()),
            'retained model files changed')
    manifest, = (Path(p) for p in assets if p.endswith('native_experts.txt'))
    require(sha(manifest) == assets[str(manifest)]['sha256'], 'expert manifest changed')
    return assets


def interpreter():
    selected = read(MODEL)['python_selected']
    path = Path(sys.executable)
    original = selected['file']
    require(str(path) == selected['path']
            and identity(path) == {key: value for key, value in original.items() if key != 'sha256'}
            and sha(path) == original['sha256'], 'use the pinned interpreter')
    return selected


def files_match(files):
    return all(sha(path) == digest for path, digest in files.items())


def current(row):
    saved = source.git(P, 'show', 'HEAD:' + str(RESULT.relative_to(P)))
    require(saved == RESULT.read_bytes() and json.loads(saved) == compact(row), 'commit this exact stage')
    require(sha(SEED) == row['seed_sha256'] and sha(row['external_inputs']['path']) == row['external_inputs']['sha256']
            and files_match(row['toolchain']) and files_match(read(Path(row['external_inputs']['path']))),
            'the inherited compiler, build tools or external inputs changed')
    for pin in (row['project'], *row['dependencies']):
        root = Path(pin['root'])
        recovered = dict(source.blobs(root, pin['revision'], pin['source_sha256']))
        require(all((root / name).read_bytes() == raw for name, raw in recovered.items()),
                'frozen source changed: ' + str(root))
    for key in ('configured_files', 'generated_inputs'):
        require(files_match(row.get(key, {})), 'frozen build output changed: ' + key)
    require(sha(MODEL) == row['model_receipt_sha256'] and interpreter() == row['interpreter']
            and model_assets() == row['assets'], 'sealed process or model identity changed')
    if 'binary' in row:
        require(sha(row['binary']['path']) == row['binary']['sha256']
                and sha(row['build_census']['path']) == row['build_census']['sha256'],
                'built executable or compiler input census changed')


def prepare():
    prior = source.git(P, 'show', PRIOR_FAILURE + ':' + str(RESULT.relative_to(P)))
    require(not ROOT.exists() and RESULT.read_bytes() == prior, 'inspect existing arena comparison')
    seed = read(SEED)
    require(seed['stage'] == 'built' and seed['passed'] and seed['ownership_closed']
            and seed['native_source_commit'] == '784e7eeb5fc95f51f57a929535d1dba58b2fd4a9',
            'require the pinned retained width-four build recipe')
    native, _ = historical_foundation(expected=seed['foundation'])
    require(seed['external_inputs'] == native['external_inputs'], 'external inputs differ from foundation')
    project = source.pin(P, (*build.common.PREFIXES, THIS))
    old = str(SEED.parent)
    configure = [arg.replace(old, str(ROOT)) for arg in seed['recipe']['configure']]
    configure[configure.index('-S') + 1] = str(P)
    require(configure[configure.index('-B') + 1] == str(ROOT / 'build'), 'fresh build root required')
    environment = {k: v.replace(old, str(ROOT)) for k, v in seed['recipe']['environment'].items()}
    # Exercise the private anonymous fallback without changing system hugetlb.
    # Run the existing buffered GGUF loader in a host fixture without inference.
    environment['STRATA_NO_LARGEPAGES'] = '1'
    require('STRATA_SYCL_ARENA_THP' not in environment, 'unexpected inherited page policy')
    assets = model_assets()
    python = interpreter()
    ROOT.mkdir(mode=0o700)
    (ROOT / 'tmp').mkdir()
    save(dict(stage='prepared', project=project, dependencies=native['dependencies'],
              toolchain={**native['toolchain'], **seed['build_tools']}, external_inputs=seed['external_inputs'],
              seed_sha256=sha(SEED), model_receipt_sha256=sha(MODEL), interpreter=python,
              configure=configure, environment=environment, assets=assets,
              policy=dict(order=ORDER, minimum_available_bytes=MIN_AVAILABLE, expected_payload_bytes=ARENA_BYTES,
                          candidate_min_pmd_fraction=0.9, admit_only=True,
                          prior_plan_refusal=PRIOR_FAILURE, dual_target_source=DUAL_TARGET,
                          interpretation='One process per arm for load and backing admission, not a startup speed claim.'),
              active=False, ownership_closed=True, commands=[]))


def memory_available():
    key, = (line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
            if line.startswith('MemAvailable:'))
    available = int(key) * 1024
    membership, = (line[3:] for line in Path('/proc/self/cgroup').read_text().splitlines()
                   if line.startswith('0::'))
    root = Path('/sys/fs/cgroup')
    group = root / membership.lstrip('/')
    for path in (group, *group.parents):
        if not path.is_relative_to(root):
            break
        ceiling = path / 'memory.max'
        if ceiling.is_file():
            limit = ceiling.read_text().strip()
            if limit != 'max':
                available = min(available, int(limit) - int((path / 'memory.current').read_text()))
    require(available >= MIN_AVAILABLE, 'insufficient available RAM for the full private arena')
    return available


def parsed(out, mode):
    lines = out.read_text().splitlines()
    backing, = (item for item in lines if item.startswith('arena_backing='))
    result, = (item for item in lines if item.startswith('arena_load '))
    values = dict(item.split('=', 1) for item in result.split()[1:])
    fields = {key: (float(val) if key == 'load_s' else int(val)) for key, val in values.items()}
    advice = 'MADV_HUGEPAGE' if mode == '1' else 'MADV_NOHUGEPAGE'
    require(f'{advice} accepted' in backing and fields['payload_bytes'] == ARENA_BYTES
            and fields['resident_bytes'] >= ARENA_BYTES
            and math.isfinite(fields['load_s']) and fields['load_s'] > 0, 'actual arena admission differs')
    require(fields['pmd_bytes'] == 0 if mode == '0' else
            fields['pmd_bytes'] * 10 >= fields['mapped_bytes'] * 9, 'actual full-size PMD coverage fails')
    return dict(mode=mode, backing=backing.split('=', 1)[1], **fields)


def execute(stage):
    row = read(ROOT / 'record.json')
    current(row)
    require(row['ownership_closed'] and not row['active'] and row['stage'] ==
            {'configure': 'prepared', 'build': 'configured', 'admit': 'built'}[stage], 'close previous stage first')
    context = build.context()
    context.ROOT = ROOT
    folder = ROOT / ('owned-' + stage)
    folder.mkdir()

    def persist():
        receipt = folder / 'execution.json'
        temp = receipt.with_suffix('.tmp')
        write(temp, dict(supervisor_pid=os.getpid(), commands=supervisor.commands))
        temp.replace(receipt)

    supervisor = owned.Owner(folder, persist)
    build_dir = ROOT / 'build'
    try:
        def run(label, argv, env=None, *, memory=12 << 30):
            entry, out, err = supervisor.run(label, argv, env or row['environment'], P,
                                             wall=2400 if label == 'compile' else 240, cpu=7200,
                                             rss_cap=memory, text_cap=16 << 20, file_cap=512 << 20,
                                             total_cap=4 << 30)
            require(owned.closed(entry) and entry['exit_code'] == 0, f'{label} failed: {err.read_text()[-1500:]}')
            return out, err

        if stage == 'configure':
            run('configure', row['configure'])
            out, _ = run('planned', ['/usr/bin/ninja', '-C', str(build_dir), '-t', 'commands', TARGET])
            allowed = {P / name: targets for name, targets in row['policy']['dual_target_source'].items()}
            planned = context.planned_compilation(out.read_text(), allowed_duplicate_targets=allowed)
            units = sorted(item['file'] for item in planned)
            require({str(P / name) for name in ('tests/core/file_expert_source_test.cpp',
                     'src/core/pinned.cu', 'src/core/expert_source.cpp')} <= set(units),
                     'production arena units missing from the build target')
            files = [build_dir / name for name in ('build.ninja', 'CMakeCache.txt', 'compile_commands.json')]
            row.update(stage='configured', planned_compilation=planned, planned_translation_units=units,
                       configured_files={str(p): sha(p) for p in [*files, *build_dir.glob('CMakeFiles/*.ninja'), out]},
                       generated_inputs={str(p): sha(p) for p in build_dir.rglob('*') if p.is_file()
                                         and p.suffix in ('.h', '.hpp', '.c', '.cpp', '.inc')})
        elif stage == 'build':
            out, _ = run('compile', ['/usr/bin/cmake', '--build', str(build_dir), '--target', TARGET, '-j', '4'])
            dep, _ = run('deps', ['/usr/bin/ninja', '-C', str(build_dir), '-t', 'deps'])
            proof = context.census(row, dep, out, minimum_translation_units=3)
            binary = build_dir / TARGET
            row.update(stage='built', build_census=proof,
                       binary=dict(path=str(binary), bytes=binary.stat().st_size, sha256=sha(binary)))
        else:
            pack, = (str(Path(p).parent) for p in row['assets'] if p.endswith('native_experts.txt'))
            native, = (p for p in row['assets'] if p.endswith('00001-of-00002.gguf'))
            binary = row['binary']['path']
            qualification, _ = run('synthetic', [binary])
            require('file_expert_source_test: PASS' in qualification.read_text().splitlines(),
                    'synthetic production loader controls failed')
            row['outcomes'] = []
            for mode in ORDER:
                available = memory_available()
                require(sha(binary) == row['binary']['sha256'] and model_assets() == row['assets'],
                        'arena build or model changed between processes')
                env = dict(row['environment'], STRATA_SYCL_ARENA_THP=mode)
                out, _ = run('arena-' + mode, [binary, '--arena-load', pack, native], env, memory=56 << 30)
                row['outcomes'].append(dict(parsed(out, mode), available_before_bytes=available))
            control, candidate = row['outcomes']
            require(control['mapped_bytes'] == candidate['mapped_bytes']
                    and control['sample_fnv64'] == candidate['sample_fnv64']
                    and model_assets() == row['assets'], 'mapped extent, sampled arena bytes or source assets differ')
            row.update(stage='closed', full_arena_admitted=True, serving_speed_qualified=False, gpu_executed=False)
    except BaseException as error:
        row.update(stage='failed', error=repr(error))
        raise
    finally:
        row['commands'] += supervisor.commands
        row.update(active=bool(supervisor.active),
                   ownership_closed=not supervisor.active and all(owned.closed(c) for c in supervisor.commands))
        save(row)
    print(row['stage'], row.get('outcomes', []), flush=True)


if __name__ == '__main__':
    action, = sys.argv[1:]
    interpreter()
    with (B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guards.no_model_owners([])
        if action == 'prepare':
            prepare()
        else:
            execute(action)
