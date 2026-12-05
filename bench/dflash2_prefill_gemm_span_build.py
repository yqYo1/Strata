"""Build one compact Q8 image for the span comparison and caller diagnostic."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_q8_jit_startup_build as startup


bank, retained, require = startup.bank, startup.retained, startup.require
source, builder = retained.source, retained.builder
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_gemm_span_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
SPAN = '415bd1b8eed0d7420ddcfd952606eae6f72562eb'
PATCH = '4e6140288e916e78bc364741b546a55d3d5e4e3d'
RUNTIME = 'src/sycl/runtime.cpp'
ADAPTER = 'src/prefill/sycl/vllm_xe2/native16.cpp'
SPAN_FILES = ('include/strata/sycl/launch.hpp', ADAPTER, RUNTIME)
PROFILE_FILES = ('include/strata/sycl/cpu_wait_profile.hpp', 'src/prefill/sycl/gemm.cpp', 'src/prefill/sycl/gemm16.cpp')
OVERLAYS = (*SPAN_FILES, *PROFILE_FILES)
GUARD_FIXTURE = 'sycl_vllm_native16_test'
GUARD_SOURCE = 'tests/sycl/vllm_native16.cpp'


def experiment():
    parent = startup.experiment()
    candidate = bank.basis.core.source.device.load_module(KEY, retained.reference.__file__)
    candidate.KEY, candidate.ROOT, candidate.TREE, candidate.THIS = KEY, ROOT, ROOT / 'source', THIS
    candidate.TARGETS = [*parent.TARGETS, GUARD_FIXTURE]
    candidate.REQUIRED = (*parent.REQUIRED, ADAPTER, RUNTIME, *PROFILE_FILES[1:], GUARD_SOURCE)
    prepare, save = candidate.prepare, candidate.save

    def inputs(revision, *, historical=False):
        fields, payload, dependencies = parent.inputs(revision, historical=historical)
        sealed = bank.previous.read(parent.ROOT / 'record.json')
        committed = candidate.validation.committed(bank.RESULT, (startup.KEY,))
        require(startup.closed(sealed, 'built') and builder.compact(sealed) == committed
                and fields['source_files'] == sealed['source_files'] and fields['recipe'] == sealed['recipe'],
                'recover the exact compact Q8 startup source and recipe')
        def changed(old, new):
            return tuple(source.git(bank.P, 'diff', '--name-only', old, new,
                                    '--', *retained.NATIVE).decode().splitlines())

        require(changed(startup.PATCH, SPAN) == SPAN_FILES and changed(SPAN, PATCH) == PROFILE_FILES
                and all(path in payload for path in OVERLAYS)
                and GUARD_SOURCE in payload and THIS in fields['controller_sources'],
                'pin the separate span and caller-clock changes and existing guard fixture')
        overlay = dict(source.blobs(bank.P, PATCH, OVERLAYS))
        payload.update(overlay)
        old, new = str(parent.ROOT), str(ROOT)
        recipe = fields['recipe']
        relocated = dict(configure=[arg.replace(old, new) for arg in recipe['configure']],
                         environment={key: value.replace(old, new) for key, value in recipe['environment'].items()},
                         targets=candidate.TARGETS)
        require(relocated['configure'][2:5] == [str(candidate.TREE), '-B', str(ROOT / 'build')],
                'preserve the effective startup configuration and source resolver')
        return dict(fields, native_source_commit=PATCH, overlay_commit=PATCH, native_base_commit=startup.PATCH,
                    overlays=bank.stage.hashed(overlay), source_files=bank.stage.hashed(payload), recipe=relocated,
                    startup_build_sha256=bank.signature(committed)), payload, dependencies

    def prepare_candidate():
        require(not (parent.ROOT / 'build').exists(),
                'close and retire the startup comparison build before creating another third generation')
        prepare()

    def publish(row):
        if row['stage'] == 'prepared':
            row['scope'] = 'Use one image for the span fixture comparison and a separate observer-overhead comparison.'
            row['retention'] = 'Keep the two phase references and this build through the two scoped comparisons.'
        save(row)

    candidate.inputs, candidate.prepare, candidate.save = inputs, prepare_candidate, publish
    return candidate


if __name__ == '__main__':
    experiment().main(*sys.argv[1:])
