"""Replay only the measured B570 ordered-exp prefill build change."""

import fcntl
from pathlib import Path
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
import dflash2_prefill_module_only_model as attribution
import dflash2_prefill_owned_kv_stage_build as repaired
import dflash2_seeded_qsa_ordered_aot_build as ordered


bank, require = ordered.bank, ordered.require
legacy, source = ordered.legacy, ordered.source
KEY = 'dflash2_prefill_two_pass_aot_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
TREE = ROOT / 'source'
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
SPECIALIZATION = '2a41321fa6c0ae4286c8df749870bd043ae3d1de'
ENABLE = '-DSTRATA_SYCL_QSA_PREFILL_PREFIX_AOT:BOOL=ON'
RULE = (
    b'option(STRATA_SYCL_QSA_PREFILL_PREFIX_AOT "Precompile ordered-exp QSA prefill kernels for Arc B570" OFF)\n'
    b'if(STRATA_SYCL_QSA_PREFILL_PREFIX_AOT)\n'
    b'  include(cmake/sycl_qsa_prefill_prefix_aot.cmake)\n'
    b'endif()\n'
)
FIXTURE = 'sycl_qsa_bf16_prefix_ordered_exp_test'


def projected_source(payload):
    overlays = dict(source.blobs(bank.P, SPECIALIZATION, ordered.PATHS))
    require(legacy.RULES not in payload and payload[legacy.BACKEND].count(legacy.PREIMAGE) == 1
            and overlays[legacy.BACKEND] == payload[legacy.BACKEND].replace(
                legacy.PREIMAGE, legacy.PREIMAGE + RULE),
            'the B570 rule must be the only change to the repaired backend file')

    guards = {b'#ifndef STRATA_QSA_ORDERED_EXP_ONLY', b'#ifndef STRATA_QSA_ORDERED_EXP_EXTERNAL', b'#endif'}
    original = [line for line in payload[legacy.UNIT].splitlines() if line.strip()]
    specialization = overlays[legacy.UNIT].splitlines()
    require(specialization.count(b'#ifndef STRATA_QSA_ORDERED_EXP_ONLY') == 2
            and specialization.count(b'#ifndef STRATA_QSA_ORDERED_EXP_EXTERNAL') == 1
            and specialization.count(b'#endif') == 3
            and original == [line for line in specialization if line.strip() and line not in guards],
            'the ordered-exp specialization must preserve all kernel bodies')
    return payload | overlays


def observed_build(base):
    proof = bank.basis.validation.committed(bank.RESULT, (attribution.KEY,))
    require(legacy.retained.closed(proof, 'closed') and proof['binary'] == base['binaries']['strata']
            and proof['native_build_sha256'] == bank.signature(legacy.builder.compact(base)),
            'complete the filtered model bracket on the exact repaired engine first')
    decision = proof['decision']
    require(decision['warm_observer_gate'] and decision['first_overhead_qualified']
            and decision['first_qsa_union_ms'] > 0, 'require matched observation of first-use QSA module creation')
    modules = proof['processes'][1]['module_timeline']['metadata']['requests'][0]['largest_modules']
    prefix = [module for module in modules if module['format'] == 'spirv'
              and any('prefix_batch_impl' in k['name'] and not k['truncated']
                      for k in module['kernel_names'])]
    require(prefix, 'the first request must identify an existing SPIR-V prefix specialization')
    return dict(key=attribution.KEY, sha256=bank.signature(proof),
                first_longest_module=prefix[0], first_qsa_ms=decision['first_qsa_union_ms'],
                clean_first_gap_ms=decision['clean_first_gap_ms'])


def inputs(revision):
    base = bank.previous.read(repaired.ROOT / 'record.json')
    require(legacy.retained.closed(base, 'built'), 'complete the repaired reference build')
    proof = observed_build(base)
    native = repaired.context().check(base)
    fields, payload, _, _ = repaired.inputs(base['source_commit'])
    require(fields['source_files'] == bank.stage.hashed(payload) == base['source_files']
            and fields['recipe'] == base['recipe'], 'reconstruct the measured base and exact compiler recipe')
    projected = projected_source(payload)
    hashes = bank.stage.hashed(projected)
    require({name for name, digest in hashes.items() if base['source_files'].get(name) != digest}
            == set(ordered.PATHS), 'the isolated prefill rule changed other engine source')

    controls = source.pin(bank.P, (THIS, ordered.THIS, legacy.THIS, repaired.THIS, attribution.THIS))['source_sha256']
    require(bank.stage.hashed(dict(source.blobs(bank.P, revision, controls))) == controls,
            'commit the exact build controllers before using the projection')
    old, new = str(repaired.ROOT), str(ROOT)
    recipe = base['recipe']
    command = [arg.replace(old, new) for arg in recipe['configure']]
    require(command[2:5] == [str(TREE), '-B', str(ROOT / 'build')]
            and not any(arg.startswith(ENABLE.split(':', 1)[0]) for arg in command)
            and [*recipe['targets'], FIXTURE] == legacy.TARGETS, 'the repaired build recipe changed')
    command.append(ENABLE)
    return dict({key: base[key] for key in ('driver', 'foundation', 'external_inputs', 'build_tools')},
                source_commit=revision, native_source_commit=revision,
                native_base_commit=base['native_source_commit'],
                controller_sources=controls, source_files=hashes, base_binary=base['binaries']['strata'],
                base_build_sha256=bank.signature(legacy.builder.compact(base)),
                recipe=dict(configure=command, targets=legacy.TARGETS,
                            environment={key: val.replace(old, new) for key, val in recipe['environment'].items()}),
                projection=dict(specialization_commit=SPECIALIZATION,
                                repaired_source_sha256=bank.signature(base['source_files']),
                                overlays={name: hashes[name] for name in ordered.PATHS}, attribution=proof,
                                extra_aot_finalizations=[list(legacy.FINALIZATION)])), projected, native, base


def context():
    ctx = bank.basis.core.source.device.load_module('repaired_two_pass_aot', ordered.__file__)
    ctx.KEY, ctx.ROOT, ctx.TREE = KEY, ROOT, TREE
    ctx.reference = SimpleNamespace(ROOT=repaired.ROOT)
    ctx.inputs = inputs
    return ctx


def main(action):
    require(sys.executable == bank.basis.reference.model.PYTHON
            and action in ('prepare', 'configure', 'compile'), 'use the pinned interpreter and a declared build stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder = legacy.builder
        builder.guards.no_model_owners([])
        ctx = context()
        legacy.KEY, legacy.ROOT, legacy.TREE = KEY, ROOT, TREE
        legacy.inputs, legacy.check = inputs, ctx.check
        builder.KEY, builder.ROOT, builder.TARGETS = KEY, ROOT, legacy.TARGETS
        builder.check, builder.save = ctx.check, legacy.save
        if action == 'prepare':
            legacy.prepare(scope='Replace the two ordered-exp JIT entrypoints in the repaired two-pass build.',
                           retention='Keep the repaired JIT reference and this candidate through the Arc fixture '
                                     'and matched model speed checks. Review first-use, warmup, context and decode '
                                     'qualification separately.')
        else:
            builder.execute(action)


if __name__ == '__main__':
    action, = sys.argv[1:]
    main(action)
