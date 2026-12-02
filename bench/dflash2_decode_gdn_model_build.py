"""Fresh dual-image Arc build with the isolated DFlash2 GDN commit candidate."""

import fcntl
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_dual_aot_build as parent


bank, builder, validation, source, require = (
    parent.bank, parent.builder, parent.validation, parent.source, parent.require)
KEY = 'dflash2_decode_gdn_model_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
TREE, BUILD = ROOT / 'source', ROOT / 'build'
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KERNEL = '6db7e3939c05ae25e345951bd52530a3029b3e7f'
OVERLAY_BASE = '54323b1d7bd4085bf0ac3e1c8197174d989c8c29'
OVERLAY = '7341c4d8bb95778c89d6343ad9e89b80e0b9a810'
COMPONENT = '8d727b540b71311a10a170e288aaa90727d28634'
COMPONENT_KEY = 'dflash2_decode_gdn_commit_v2'
HEADER = 'include/strata/core/verify.hpp'
KERNEL_HEADER = 'include/strata/kernels/fused_gdn.hpp'
KERNEL_SOURCE = 'src/kernels/sycl/fused_gdn.cpp'
FIXTURE = 'sycl_verifier_retirement_test'
FIXTURE_SOURCE = 'tests/sycl/verifier_retirement.cpp'
FIXTURE_OBJECT = f'CMakeFiles/{FIXTURE}.dir/{FIXTURE_SOURCE}.o'
VERIFIER_FILES = (HEADER, 'src/core/verify.cpp', FIXTURE_SOURCE, 'include/strata/sycl/decode_segment_clocks.hpp')
VERIFIER_OBJECTS = {
    'CMakeFiles/strata_engine.dir/src/core/verify.cpp.o',
    'CMakeFiles/strata.dir/src/program/generate.cpp.o',
    'CMakeFiles/strata_full_context_diagnostic.dir/src/program/generate.cpp.o',
}
COMPILE_DATABASE = '0a635896ea515bf209b01020a5c2f64f46ebc7bcc3cb599d1ed5182140946d5c'
CONTINUATION = 'dflash2_prefill_dual_aot_continuation_v1'


def kernel_addition(path, start, end):
    before, after = [validation.git('show', revision + ':' + path)
                     for revision in (KERNEL + '^', KERNEL)]
    left = after.index(start)
    right = after.index(end, left)
    require(after[:left] + after[right:] == before, 'unexpected component source delta: ' + path)
    return after[left:right]


def project(payload):
    merge = parent.previous.repaired.observer.parent.overlay.merge_delta
    delta = {}
    for name in VERIFIER_FILES:
        before = payload[name]
        after = merge(before, name, OVERLAY_BASE, OVERLAY)
        require(after != before and merge(after, name, OVERLAY, OVERLAY_BASE) == before,
                'the verifier delta must reverse on the measured source: ' + name)
        delta[name] = after
    declaration = kernel_addition(KERNEL_HEADER, b'/// Commit the accepted prefix', b'#endif')
    definition = kernel_addition(KERNEL_SOURCE, b'\n\nvoid gdn_decode_commit_state(', b'\n} // namespace strata::kernels')
    for name, anchor, insertion in (
        (KERNEL_HEADER, b'}  // namespace strata::kernels', b'#ifdef STRATA_ENABLE_SYCL\n' + declaration + b'#endif\n\n'),
        (KERNEL_SOURCE, b'\n} // namespace strata::kernels', definition),
    ):
        before = payload[name]
        require(before.count(anchor) == 1 and b'gdn_decode_commit_state(' not in before,
                'unexpected measured kernel source: ' + name)
        delta[name] = before.replace(anchor, insertion + anchor)
    return delta


def archived_build(module):
    row = bank.previous.read(module.ROOT / 'record.json')
    receipt = builder.compact(row)
    require(parent.legacy.retained.closed(row, 'built')
            and receipt == validation.committed(bank.RESULT, (module.KEY,)),
            'require the original committed build receipt: ' + module.KEY)
    return row, bank.signature(receipt)


def recover_dual_source(measured):
    previous = parent.previous
    repaired, repaired_sha = archived_build(previous.repaired)
    aot, aot_sha = archived_build(previous)
    require(aot['base_binary'] == repaired['binaries']['strata']
            and aot['base_build_sha256'] == repaired_sha
            and measured['projection']['measured_aot_build_sha256'] == aot_sha
            and measured['base_binary'] == repaired['binaries']['strata']
            and measured['base_build_sha256'] == repaired_sha, 'dual-image build ancestry changed')
    fields, payload, native, _ = previous.repaired.inputs(repaired['source_commit'])
    require(bank.stage.hashed(payload) == fields['source_files'] == repaired['source_files']
            and fields['recipe'] == repaired['recipe'], 'recover the exact repaired source and recipe')
    original = previous.projected_source(payload)
    require(bank.stage.hashed(original) == aot['source_files']
            and previous.observed_build(repaired) == aot['projection']['attribution'],
            'recover the original AOT source and its build proof')
    merge = previous.repaired.observer.parent.overlay.merge_delta
    projected = {path: merge(original[path], path, parent.PATCH + '^', parent.PATCH) for path in parent.OVERLAYS}
    require(bank.stage.hashed(projected) == parent.OVERLAYS
            and all(merge(patched, name, parent.PATCH, parent.PATCH + '^') == original[name]
                    for name, patched in projected.items()), 'recover the four reversible dual-image overlays')
    recovered = original | projected
    require(bank.stage.hashed(recovered) == measured['source_files']
            and bank.stage.hashed(dict(source.blobs(bank.P, measured['source_commit'],
                                                   measured['controller_sources'])))
                == measured['controller_sources'], 'dual-image source or original controller proof differs')
    return recovered, native


def inputs(revision):
    measured, identity = archived_build(parent)
    binary = measured['binaries']['strata']
    require(bank.sha(binary['path']) == binary['sha256'], 'the measured dual-image executable changed')
    payload, native = recover_dual_source(measured)

    component = bank.previous.historic(COMPONENT, COMPONENT_KEY)
    require(component == validation.committed(bank.RESULT, (COMPONENT_KEY,))
            and parent.legacy.retained.closed(component, 'closed')
            and component['decision']['eligible_accepted_lengths'] == [1, 2, 4],
            'require the closed state parity and repeated component gains')
    for name in VERIFIER_FILES:
        require((bank.P / name).read_bytes() == validation.git('show', OVERLAY + ':' + name),
                'the committed verifier overlay changed: ' + name)

    controls = source.pin(bank.P, (THIS, *measured['controller_sources'], 'bench/sycl', 'tools/sycl',
                                   *bank.basis.POLICIES))['source_sha256']
    require(bank.stage.hashed(dict(source.blobs(bank.P, revision, controls))) == controls,
            'commit the exact build inputs')
    delta = project(payload)
    hashes = bank.stage.hashed(delta)
    old = str(parent.ROOT)
    recipe = measured['recipe']
    configure = [arg.replace(old, str(ROOT)) for arg in recipe['configure']]
    require(configure[2:5] == [str(TREE), '-B', str(BUILD)] and FIXTURE not in recipe['targets'],
            'relocate the original build recipe and add the verifier fixture')
    fields = {key: measured[key] for key in ('driver', 'foundation', 'external_inputs', 'build_tools')}
    fields.update(native_source_commit=OVERLAY, source_commit=revision, controller_sources=controls,
                  source_files=measured['source_files'] | hashes, base_binary=measured['binaries']['strata'],
                  base_build_sha256=identity, component_evidence_sha256=bank.signature(component),
                  recipe=dict(configure=configure, targets=[*recipe['targets'], FIXTURE],
                              environment={k: v.replace(old, str(ROOT)) for k, v in recipe['environment'].items()}),
                  projection=dict(measured['projection'], gdn_kernel_commit=KERNEL, gdn_overlays=hashes,
                                  compile_database_sha256=COMPILE_DATABASE))
    require(bank.stage.hashed(payload | delta) == fields['source_files'], 'unexpected native source change')
    return fields, payload | delta, native, measured


def verify_objects(row, measured):
    actual = row['actual_inputs']
    original_objects = {Path(p).relative_to(parent.ROOT / 'build') for p in measured['actual_inputs']['objects']}
    objects = {Path(p).relative_to(BUILD) for p in actual['objects']}
    require(objects == original_objects | {Path(FIXTURE_OBJECT)}
            and actual['fresh_objects'] == len(objects)
            and not actual['partial_archive_reuse'] and actual['uncovered'] == 0,
            'require all previous objects and the verifier fixture from a fresh build')

    deps = subprocess.check_output(['/usr/bin/ninja', '-t', 'deps'], cwd=BUILD, text=True, timeout=30)
    includers = set()
    for block in deps.split('\n\n'):
        lines = block.strip('\n').splitlines()
        if not lines or not any(line.strip() == str(TREE / HEADER) for line in lines[1:]):
            continue
        output, detail = lines[0].split(': ', 1)
        require(detail.endswith('(VALID)'), 'missing valid verifier dependency evidence: ' + output)
        includers.add(output)
    require(includers == VERIFIER_OBJECTS | {FIXTURE_OBJECT}
            and set(map(Path, includers)).issubset(objects), 'not every verifier-header consumer was rebuilt')
    require(all(actual['compiled'].get(str(TREE / p)) == h
                for p, h in row['projection']['gdn_overlays'].items())
            and all(bank.sha(p) == h for group in bank.previous.ACTUAL for p, h in actual[group].items())
            and set(row['binaries']) == set(row['recipe']['targets'])
            and all(Path(b['path']).stat().st_size == b['bytes'] and bank.sha(b['path']) == b['sha256']
                    for b in row['binaries'].values()), 'candidate compiler or executable identity changed')


def check(row, committed=True):
    if committed:
        require(validation.committed(bank.RESULT, (KEY,)) == builder.compact(row),
                'commit the preceding GDN build stage')
    fields, _, native, measured = inputs(row['source_commit'])
    require(all(row[k] == v for k, v in fields.items())
            and {p.relative_to(TREE).as_posix() for p in TREE.rglob('*') if p.is_file()} == fields['source_files'].keys()
            and all(bank.sha(TREE / p) == h for p, h in fields['source_files'].items())
            and row['driver'] == builder.guards.driver_guard()
            and all(bank.sha(p) == h for group in ('build_tools', 'configured_files')
                    for p, h in row.get(group, {}).items()), 'frozen GDN source or recipe inputs changed')
    if row['stage'] in ('configured', 'built'):
        commands = json.loads((BUILD / 'compile_commands.json').read_text().replace(str(ROOT), '<build-root>'))
        require(bank.signature(commands) == COMPILE_DATABASE, 'configured translation commands changed')
    if row['stage'] == 'built':
        verify_objects(row, measured)
    return native


def save(row):
    if row['stage'] == 'configured':
        paths = [*(BUILD / name for name in ('CMakeCache.txt', 'build.ninja', 'compile_commands.json')),
                 *sorted((BUILD / 'CMakeFiles').glob('*.ninja'))]
        row['configured_files'] = {str(p): bank.sha(p) for p in paths}
    builder.write(ROOT / 'record.json', row)
    data = bank.previous.read(bank.RESULT)
    data[KEY] = builder.compact(row)
    builder.write(bank.RESULT, data)


def prepare(revision):
    comparison = validation.committed(bank.RESULT, (CONTINUATION,))
    require(not comparison['active'] and comparison['ownership_closed']
            and comparison['stage'] in ('closed', 'failed'),
            'finish the serialized dual-image comparison before a new build')
    require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'one fresh build generation')
    fields, payload, _, _ = inputs(revision)
    ROOT.mkdir(mode=0o700)
    for name in ('owned', 'tmp', 'cache'):
        (ROOT / name).mkdir(mode=0o700)
    for name, raw in payload.items():
        path = TREE / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    row = dict(fields, stage='prepared', commands=[], active=False, passed=False, complete=False,
               ownership_closed=True, scope='Isolate the state-only GDN commit and its graph retirement fixture.',
               retention='Keep this image through phase, state and matched generation tests. '
                         'Retire it at the first failed gate or at the model decision.')
    check(row, committed=False)
    save(row)


def main(action):
    require(sys.executable == bank.basis.reference.model.PYTHON
            and action in ('source-check', 'prepare', 'configure', 'compile'), 'select a pinned build stage')
    revision = validation.git('rev-parse', 'HEAD').decode().strip()
    if action == 'source-check':
        fields, _, _, _ = inputs(revision)
        print(f'Recovered {len(fields["source_files"])} source inputs with '
              f'{len(fields["projection"]["gdn_overlays"])} GDN overlays.')
        return
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        if action == 'prepare':
            prepare(revision)
        else:
            builder.ROOT = ROOT
            builder.TARGETS = bank.previous.read(ROOT / 'record.json')['recipe']['targets']
            builder.check, builder.save = check, save
            builder.execute(action)


if __name__ == '__main__':
    main(*sys.argv[1:])
