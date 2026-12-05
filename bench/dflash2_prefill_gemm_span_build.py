"""Build the compact Q8 image with one isolated prefill GEMM span change."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_q8_jit_startup_build as startup


bank, retained, require = startup.bank, startup.retained, startup.require
source, builder = retained.source, retained.builder
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_gemm_span_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
PATCH = '2a58b16175d425d1273a8aa34c4fe0281f67692b'
RUNTIME = 'src/sycl/runtime.cpp'
ADAPTER = 'src/prefill/sycl/vllm_xe2/native16.cpp'
OVERLAYS = ('include/strata/sycl/launch.hpp', ADAPTER, RUNTIME)
GUARD_FIXTURE = 'sycl_vllm_native16_test'
GUARD_SOURCE = 'tests/sycl/vllm_native16.cpp'


def experiment():
    parent = startup.experiment()
    candidate = bank.basis.core.source.device.load_module(KEY, retained.reference.__file__)
    candidate.KEY, candidate.ROOT, candidate.TREE, candidate.THIS = KEY, ROOT, ROOT / 'source', THIS
    candidate.TARGETS = [*parent.TARGETS, GUARD_FIXTURE]
    candidate.REQUIRED = (*parent.REQUIRED, ADAPTER, RUNTIME, GUARD_SOURCE)
    prepare, save = candidate.prepare, candidate.save

    def inputs(revision, *, historical=False):
        fields, payload, dependencies = parent.inputs(revision, historical=historical)
        sealed = bank.previous.read(parent.ROOT / 'record.json')
        committed = candidate.validation.committed(bank.RESULT, (startup.KEY,))
        require(startup.closed(sealed, 'built') and builder.compact(sealed) == committed
                and fields['source_files'] == sealed['source_files'] and fields['recipe'] == sealed['recipe'],
                'recover the exact compact Q8 startup source and recipe')
        delta = source.git(bank.P, 'diff', '--name-only', startup.PATCH, PATCH,
                           '--', *retained.NATIVE).decode().splitlines()
        require(tuple(delta) == OVERLAYS and all(path in payload for path in OVERLAYS)
                and GUARD_SOURCE in payload and THIS in fields['controller_sources'],
                'change only the three span sources and pin the existing guard fixture')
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
            row['scope'] = 'Compare individual and batched span checks on the same Xe2 GEMM image and fixtures.'
            row['retention'] = 'Keep the two independent phase references and this build through the span comparison.'
        save(row)

    candidate.inputs, candidate.prepare, candidate.save = inputs, prepare_candidate, publish
    return candidate


if __name__ == '__main__':
    experiment().main(*sys.argv[1:])
