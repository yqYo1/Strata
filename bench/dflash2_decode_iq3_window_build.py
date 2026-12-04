"""Build the width-scoped IQ3_XXS decode candidate after its CPU replay closes."""

import fcntl
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_candidate_sycl_syntax as syntax


bank, require, validation = syntax.bank, syntax.require, syntax.validation
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_iq3_window_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
VERIFY_UNITS = {name for name, _ in syntax.IQ3_UNITS} | {
    'src/kernels/cpu/native_expert.cpp',
    'src/kernels/cpu/iq_single_avx2.cpp',
    'src/kernels/cpu/pool.cpp',
}


def eligible_selectors(cpu):
    require(cpu['stage'] == 'closed' and cpu['ownership_closed'] and not cpu['active']
            and not cpu['gpu_executed'] and len(cpu['processes']) == 20
            and cpu['iq3_sign_selectors'] == {'stock': '0', 'width4-table': 'width4-table',
                                             'width2-expanded': 'width2-expanded', 'by-width': 'by-width'},
            'close the complete width-scoped CPU replay before selecting model arms')
    eligibility = {cell['width']: {comparison['candidate']: comparison['eligible']
                                  for comparison in cell['comparisons'] if comparison['reference'] == 'stock'}
                   for cell in cpu['iq3_sign_result']}
    selectors = [mode for width, mode in ((2, 'width2-expanded'), (4, 'width4-table'))
                 if eligibility[width][mode]]
    if len(selectors) == 2 and all(eligibility[width]['by-width'] for width in (0, 2, 4)):
        selectors.append('by-width')
    require(selectors, 'no width-scoped CPU improvement qualifies for a model comparison')
    return ['0', *selectors]


def context():
    load = bank.basis.core.source.device.load_module
    ctx = load('decode_iq3_window_native', bank.P / 'bench/dflash2_decode_query_drafter_build.py')
    ctx.KEY, ctx.ROOT, ctx.TREE = KEY, ROOT, ROOT / 'source'
    ctx.TARGETS = list(ctx.primary.TARGETS)
    ctx.CONTROLLERS = (*ctx.CONTROLLERS, THIS, syntax.THIS, 'bench/sycl/cpu_roofline/fixed_replay.py')

    def inputs(revision, *, historical=False):
        fields, _, original = ctx.retained_inputs(revision, historical=historical)
        cpu = json.loads(validation.git('show', f'{revision}:{syntax.IQ3_CPU_RESULT}'))
        if not historical:
            require(cpu == validation.committed(bank.P / syntax.IQ3_CPU_RESULT),
                    'the width-scoped CPU result changed')
        selectors = eligible_selectors(cpu)
        _, project_revision, payload, _ = syntax.iq3_projection(cpu, historical=historical)
        files = bank.stage.hashed(payload)
        require(files.keys() >= VERIFY_UNITS
                and '-DSTRATA_CPU_ARCH:STRING=znver3' in fields['recipe']['configure'],
                'require the reviewed CPU/SYCL sources and Zen 3 build recipe')
        fields.update(native_source_commit=project_revision, source_files=files,
                      overlays={p: files[p] for p in sorted(VERIFY_UNITS)},
                      cpu_evidence_sha256=bank.signature(cpu), eligible_iq3_selectors=selectors,
                      controls='One coherent executable. Verify stock against the retained phase references, then compare only the qualified selectors.')
        return fields, payload, original

    ctx.inputs = inputs
    return ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('prepare', 'configure', 'compile'),
            'use the pinned Python and one declared engine build stage')
    ctx = context()
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder = ctx.builder
        builder.guards.no_model_owners([])
        builder.ROOT, builder.KEY, builder.TARGETS = ROOT, KEY, ctx.TARGETS
        builder.check, builder.save = ctx.check, ctx.save
        if action == 'prepare':
            ctx.prepare(scope='Coherent width-scoped IQ3_XXS engine with stock off by default.',
                        retention='Retain the validated phase references until the same-binary model comparison closes.')
        else:
            builder.execute(action)
