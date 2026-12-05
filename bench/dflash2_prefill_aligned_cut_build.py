"""Build the aligned-cut prefill candidate from the qualified Q8 source."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_q8_value_build as reference


bank, builder, require = reference.bank, reference.builder, reference.require
source = reference.source
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_aligned_cut_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
CALLER_BUILD = bank.B / 'dflash2-prefill-gemm-span-native-v1' / 'build'
BASE = '8aa22aae602f9e30d88bc5be0abf7836ac7a4337'
CUT = 'cd4cf159bd5cfd2529e0b8210696442770f42bde'
REFERENCE_RECORD = '7d3e96480dc5c6fb3c53d680f343841beefba8e4'
NATIVE = ('CMakeLists.txt', 'cmake', 'include', 'src', 'third_party', 'tests')
CHANGES = ('include/strata/prefill/expert_bank_plan.hpp', 'src/prefill/layer_major.inc',
           'src/prefill/layer_major_plan_test.cpp')


def derive(key, patch, changes, controller, *, configure_flags=()):
    root = bank.B / key.replace('_', '-')
    candidate = bank.basis.core.source.device.load_module(key, reference.__file__)
    candidate.KEY, candidate.ROOT, candidate.TREE, candidate.THIS = key, root, root / 'source', controller

    def inputs(revision, *, historical=False):
        retained = bank.previous.read(reference.ROOT / 'record.json')
        archive = bank.previous.historic(REFERENCE_RECORD, reference.KEY)
        require(reference.foundation.retained.closed(retained, 'built')
                and retained['native_source_commit'] == BASE and builder.compact(retained) == archive,
                'require the exact retained compact Q8 build')
        native = retained['binaries']['strata']
        references = dict(prefill=native, decode=retained['retained_references']['decode'])
        require(all(Path(item['path']).stat().st_size == item['bytes']
                    and bank.sha(item['path']) == item['sha256'] for item in references.values()),
                'a retained phase reference changed')
        delta = source.git(bank.P, 'diff', '--name-only', BASE, patch, '--', *NATIVE).decode().splitlines()
        require(tuple(delta) == changes, 'the candidate changes unrelated native source')

        foundation = retained['foundation']
        original_path = builder.original.ROOT / 'record.json'
        require(bank.sha(original_path) == foundation['original_record_sha256'],
                'the original compiler and dependency record changed')
        original = bank.previous.read(original_path)
        external = retained['external_inputs']
        require(original['external_inputs'] == external and bank.sha(external['path']) == external['sha256']
                and all(bank.sha(path) == digest for path, digest in
                        (original['toolchain'] | retained['build_tools']).items()),
                'a pinned compiler or external build input changed')
        for dependency in original['dependencies']:
            checkout, pins = Path(dependency['root']), dependency['source_sha256']
            require(bank.stage.hashed(dict(source.blobs(checkout, dependency['revision'], pins))) == pins
                    and all(bank.sha(checkout / path) == digest for path, digest in pins.items()),
                    'a pinned dependency source changed: ' + str(checkout))
        runtime = foundation['runtime_manifest']
        require(retained['driver'] == builder.guards.driver_guard()
                and bank.sha(runtime['path']) == runtime['sha256'], 'the qualified driver or runtime record changed')
        providers = bank.previous.read(Path(runtime['path']))
        require(len(providers) == runtime['files'] and all(bank.sha(path) == sha for path, sha in providers.items()),
                'a pinned runtime provider changed')

        names = source.git(bank.P, 'ls-tree', '-r', '--name-only', revision, '--', 'bench', 'tools').decode().splitlines()
        paths = [name for name in names if name.endswith('.py') and '/results/' not in name]
        require(THIS in paths and controller in paths, 'commit the derivative build controllers first')
        controls = bank.stage.hashed(dict(source.blobs(bank.P, revision, [*paths, 'bench.sh'])))
        if not historical:
            require(all(bank.sha(bank.P / path) == digest for path, digest in controls.items()),
                    'commit the exact candidate build controls')

        payload = dict(source.blobs(bank.P, BASE, retained['source_files']))
        require(bank.stage.hashed(payload) == retained['source_files'], 'cannot recover the compact Q8 source')
        overlay = dict(source.blobs(bank.P, patch, changes))
        payload.update(overlay)
        old, new = str(reference.ROOT), str(root)
        recipe = retained['recipe']
        require(recipe['targets'] == candidate.TARGETS and recipe['configure'][2] == str(reference.TREE),
                'retain the original source resolver and same-build targets')
        options = {flag.split(':', 1)[0].split('=', 1)[0] for flag in configure_flags}
        require(not any(arg.split(':', 1)[0].split('=', 1)[0] in options for arg in recipe['configure']),
                'the retained recipe already sets a candidate option')
        relocated = dict(recipe, configure=[arg.replace(old, new) for arg in recipe['configure']] + list(configure_flags),
                         environment={key: value.replace(old, new) for key, value in recipe['environment'].items()})
        fields = {key: retained[key] for key in ('foundation', 'external_inputs', 'build_tools', 'driver')}
        fields.update(source_commit=revision, native_source_commit=patch, native_base_commit=BASE, overlay_commit=patch,
                      overlays=bank.stage.hashed(overlay), source_files=bank.stage.hashed(payload),
                      controller_sources=controls, fixed_cut_native_build_sha256=bank.signature(archive),
                      retained_references=references, recipe=relocated)
        return fields, payload, original

    candidate.inputs = inputs
    return candidate


def experiment():
    candidate = derive(KEY, CUT, CHANGES, THIS)
    candidate.REQUIRED = (*candidate.REQUIRED, 'src/prefill/prefill.cpp')
    prepare, save = candidate.prepare, candidate.save

    def prepare_cut():
        require(not CALLER_BUILD.exists(), 'retire the closed GEMM caller build before preparing this generation')
        source.git(bank.P, 'merge-base', '--is-ancestor', CUT, 'HEAD')
        prepare()

    def publish(row):
        if row['stage'] == 'prepared':
            row['scope'] = 'Compare fixed and earlier cut placement on one coherent compact Q8 image.'
            row['retention'] = 'Keep both phase references and this candidate through the cut and handoff checks.'
        save(row)

    candidate.prepare, candidate.save = prepare_cut, publish
    return candidate


if __name__ == '__main__':
    experiment().main(*sys.argv[1:])
