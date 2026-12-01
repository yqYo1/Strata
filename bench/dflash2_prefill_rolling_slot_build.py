"""Build the rolling-slot fixture against the exact current B570 Runtime."""

import fcntl
from pathlib import Path
import shlex
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_owned_kv_stage_warmup as reference
import measurement_owner as supervision


bank, basis, require = reference.bank, reference.basis, reference.require
P, B = bank.P, bank.B
RESULT = bank.RESULT.with_name('cpu-profiler-current.json')
KEY = 'prefill_rolling_slot_build_v3'
ROOT = B / KEY.replace('_', '-')
TIMING_KEY = 'dflash2_prefill_two_pass_aot_speed_v1'
METADATA_KEY = 'prefill_rolling_slot_metadata_v1'
DATA_KEY = 'prefill_rolling_slot_data_v1'
FIXTURE = 'tests/sycl/prefill_rolling_slot.cpp'
RUNTIME = 'src/sycl/runtime.cpp'
THIS = Path(__file__).resolve().relative_to(P).as_posix()
TRANSPORT = ('tools/sycl/measurement_owner.py', 'tools/sycl/measurement_guards.py')
L0 = '/usr/lib/x86_64-linux-gnu/libze_loader.so.1.32.0'
LIMITS = dict(wall=150, cpu=180, rss_cap=4 << 30, text_cap=2 << 20,
              file_cap=48 << 20, total_cap=128 << 20)


def source_inputs(revision):
    entries = {}
    for name, original in bank.stage.source.blobs(P, revision, (THIS, FIXTURE, *TRANSPORT)):
        require((P / name).read_bytes() == original, 'commit exact rolling-slot input: ' + name)
        entries[name] = bank.sha(P / name)
    return entries


def plan(revision):
    native = reference.build_reference()
    binding = basis.validation.committed(RESULT, (METADATA_KEY,))
    require(binding['stage'] == 'closed' and binding['passed'] and binding['ownership_closed'] and
            binding['application_enqueues'] == 0 and binding['compute_group'] == binding['stock_group'] == 0 and
            binding['explicit_copy_group'] == 1 and not binding['fresh_faults'], 'original copy-only binding proof required')
    data_gate = basis.validation.committed(RESULT, (DATA_KEY,))
    require(data_gate['stage'] == 'closed' and data_gate['passed'] and data_gate['ownership_closed'] and
            len(data_gate['results']) == 7 and all(x['passed'] and not x['fresh_faults'] for x in data_gate['results']),
            'complete the original explicit-queue data and cancellation tests')
    source = reference.build.ROOT / 'source'
    database = reference.build.ROOT / 'build' / 'compile_commands.json'
    require(bank.sha(database) == native['configured_files'][str(database)], 'native compile database changed')
    runtime = source / RUNTIME
    command, = (entry for entry in bank.previous.read(database) if entry['file'] == str(runtime))
    argv = shlex.split(command['command'])
    out = argv.index('-o')
    require(argv[out + 2:] == ['-c', str(runtime)], 'unexpected native compiler command shape')
    compiler, *flags = argv[:out]
    source_pins = source_inputs(revision)
    objects = [ROOT / name for name in ('runtime.o', 'fixture.o')]
    recipe = []
    for unit, obj in zip((runtime, P / FIXTURE), objects, strict=True):
        recipe.append([compiler, *flags, '-MD', '-MT', str(obj), '-MF', str(obj) + '.d',
                       '-c', str(unit), '-o', str(obj)])
    gcc, = (arg for arg in flags if arg.startswith('--gcc-install-dir='))
    recipe.append([compiler, '-v', '-fsycl', '-fsycl-id-queries-range=size_t', gcc, '-Wl,-t',
                   *map(str, objects), L0, '-o', str(ROOT / 'prefill_rolling_slot')])
    external = native['external_inputs']
    require(bank.sha(external['path']) == external['sha256'], 'native compiler inventory changed')
    runtime_manifest = basis.validation.committed(bank.RESULT, (TIMING_KEY, 'runtime_manifest'))
    require(bank.sha(runtime_manifest['path']) == runtime_manifest['sha256'], 'native runtime inventory changed')
    allowed = {str((source / name).resolve()): sha for name, sha in native['source_files'].items()}
    allowed.update(bank.previous.read(Path(external['path'])))
    runtime_inputs = bank.previous.read(Path(runtime_manifest['path']))
    require(len(runtime_inputs) == runtime_manifest['files'] and
            all(allowed[name] == runtime_inputs[name] for name in allowed.keys() & runtime_inputs.keys()),
            'runtime and compiler inventories disagree')
    allowed.update(runtime_inputs)
    allowed[str((P / FIXTURE).resolve())] = source_pins[FIXTURE]
    for name in (compiler, L0, str(runtime)):
        require(bank.sha(name) == allowed.get(str(Path(name).resolve())), 'unqualified build input: ' + name)
    environment = dict(native['recipe']['environment'], TMPDIR=str(ROOT / 'tmp'), XDG_CACHE_HOME=str(ROOT / 'cache'))
    require('LD_PRELOAD' not in environment, 'do not preload validation into the compiler')
    record = dict(source_commit=revision, source_inputs=source_pins, native_source_commit=native['native_source_commit'],
                  native_build_sha256=bank.signature(bank.builder.compact(native)), external_inputs=external,
                  runtime_manifest=runtime_manifest, original_binding_sha256=bank.signature(binding),
                  original_data_sha256=bank.signature(data_gate),
                  compiler_sha256=bank.sha(compiler), build_environment=environment, recipe=recipe, budgets=LIMITS,
                  scope='Two fresh compilations and one link. Add post-drain device event observations to the explicit data fixture.',
                  retention='Keep through the data correctness, cancellation and device-timing decisions.')
    return record, allowed, objects


def write(row):
    bank.stage.write(ROOT / 'record.json', row)
    results = bank.previous.read(RESULT)
    results[KEY] = row
    bank.stage.write(RESULT, results)


def prepare():
    require(not ROOT.exists() and KEY not in basis.validation.committed(RESULT), 'fresh rolling-slot plan required')
    revision = basis.validation.git('rev-parse', 'HEAD').decode().strip()
    planned, _, _ = plan(revision)
    ROOT.mkdir(mode=0o700)
    for name in ('tmp', 'cache'):
        (ROOT / name).mkdir(mode=0o700)
    write(dict(planned, stage='prepared', active=False, complete=False, ownership_closed=True, passed=False))


def actual_inputs(objects, owner, link_log, allowed):
    paths = []
    for obj in objects:
        tokens = shlex.split(Path(str(obj) + '.d').read_text().replace('\\\n', ''))
        require(tokens and tokens[0] == str(obj) + ':', 'compiler dependency target differs')
        paths.extend(tokens[1:])
    links = [line.strip() for line in link_log.read_text().splitlines() if line.startswith('/')]
    require(paths and L0 in links and any(Path(path).name.startswith('libsycl.') for path in links),
            'compiler and SYCL/Level Zero link evidence required')
    require(all(str(obj) in owner.commands[-1]['argv'] for obj in objects), 'fresh link object missing')
    found = {}
    for name in dict.fromkeys(paths + links):
        path = Path(name)
        require(path.is_absolute(), 'relative native dependency: ' + name)
        if path.is_relative_to(ROOT / 'tmp'):
            continue
        real = str(path.resolve(strict=True))
        require(bank.sha(path) == allowed.get(real), 'unqualified actual build input: ' + name)
        found[real] = allowed[real]
    return found


def build():
    row = bank.previous.read(ROOT / 'record.json')
    plan_now, allowed, objects = plan(row['source_commit'])
    require(row['stage'] == 'prepared' and row == basis.validation.committed(RESULT, (KEY,))
            and all(row[key] == value for key, value in plan_now.items()), 'commit the exact prepared build')
    require(not (ROOT / 'ownership.json').exists(), 'one build attempt per plan')
    owner = supervision.Owner(ROOT / 'owned', lambda: bank.stage.write(ROOT / 'ownership.json', owner.commands))
    row['active'] = True
    write(row)
    try:
        for index, command in enumerate(row['recipe'][:-1]):
            got, _, _ = owner.run(f'compile-{index}', command, row['build_environment'], P, **LIMITS)
            require(supervision.closed(got) and got['exit_code'] == 0, 'rolling-slot compilation failed')
        object_pins = {str(obj): bank.sha(obj) for obj in objects}
        got, link_log, _ = owner.run('link', row['recipe'][-1], row['build_environment'], P, **LIMITS)
        require(supervision.closed(got) and got['exit_code'] == 0, 'rolling-slot link failed')
        require(all(bank.sha(obj) == sha for obj, sha in object_pins.items()), 'link inputs changed')
        allowed.update(object_pins)
        used = actual_inputs(objects, owner, link_log, allowed)
        bank.stage.write(ROOT / 'actual-inputs.json', used)
        binary = ROOT / 'prefill_rolling_slot'
        row.update(stage='built', passed=True, complete=True, objects=object_pins,
                   actual_inputs_sha256=bank.signature(used), actual_inputs_count=len(used),
                   binary=dict(path=str(binary), bytes=binary.stat().st_size, sha256=bank.sha(binary)))
    except Exception as error:
        row.update(stage='build-failed', error=str(error))
        raise
    finally:
        row['active'] = False
        row['ownership_closed'] = all(supervision.closed(entry) for entry in owner.commands)
        write(row)


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', 'build'),
            'use the pinned Python and a declared build stage')
    with (B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        (prepare if action == 'prepare' else build)()
