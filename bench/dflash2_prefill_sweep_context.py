"""Qualify the standalone DFlash2 residual sweep with matched physical fills."""

import fcntl
from pathlib import Path
import re
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
import dflash2_prefill_sweep_build as sweep
import dflash2_primary_checks as checks
import dflash2_primary_context as physical
import dflash2_prefill_sweep_trace as trace
import dflash2_qsa_prefix_aot_context as adapters

bank, basis, require = physical.bank, physical.basis, physical.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
CHECKS = 'dflash2_prefill_sweep_checks_v1'
CONTEXT = 'dflash2_prefill_sweep_physical_v1'
SELECTOR = 'STRATA_SYCL_PREFILL_SPLIT_HOST_RESIDUAL'
AUDIT = 'STRATA_DFLASH2_TAP_PAYLOAD_AUDIT'
ORDER = (*physical.ORDER, 'full-split')
CONTROLLERS = (THIS, sweep.THIS, checks.THIS, physical.THIS, adapters.THIS,
               Path(trace.__file__).resolve().relative_to(bank.P).as_posix())
PLAN = dict(order=['host', *ORDER],
            scope='Independent processes on one projected build. Preserve the original standalone DFlash2 '
                  'copy writer and token bytes. Enable tap auditing in both full-context arms.',
            gates='Host and device fixtures, short handoff, ordinary host spill and three split passes. '
                  'Require absolute KV and tap coverage, a checked 262144th slot and zero generated tokens. '
                  'Record layer digests and any differences. State parity, STOP and live RESTORE are separate gates.',
            stop='Stop on the first missing extent, unexpected route, runtime error, ownership failure or Xe fault.')


def admitted_build():
    native = bank.previous.read(sweep.ROOT / 'record.json')
    require(native['stage'] == 'built' and native['passed'] and native['complete']
            and native['ownership_closed'] and not native['active'], 'require the closed sweep build')
    sweep.context().check(native)
    return native, native['native_validation_probe']


def fixtures(action):
    ctx = adapters.cloned_controller(checks, CHECKS)
    ctx.THIS, ctx.build = THIS, admitted_build
    pins = adapters.pin_reader(lambda _: {}, CONTROLLERS)
    if action == 'prepare':
        save = ctx.save

        def save_pinned(row):
            row['qualification_sources'] = pins(row['controller_commit'])
            save(row)

        ctx.save = save_pinned
        ctx.prepare()
    else:
        row = bank.previous.read(ctx.ROOT / 'record.json')
        require(row['qualification_sources'] == pins(row['controller_commit']), 'fixture controller changed')
        ctx.execute(action)


def case_environment(env, case):
    require(SELECTOR not in env and AUDIT not in env, 'unexpected inherited sweep or audit selector')
    return dict(env, **{SELECTOR: str(int(case['name'] == 'full-split')), AUDIT: str(int(case['full']))})


def split_full_evidence(ctx, stdout, stderr, row, pid):
    proof = basis.validation.preload_evidence(stderr, pid)
    require(proof['loader'] == row['native_validation_probe']['loader']['path']
            and not re.search(r'UR_RESULT_ERROR_|ZE_RESULT_ERROR_|terminate called|teardown uncertain|'
                              r'cleanup failed|strata mtp: draft layer loaded', stderr),
            'runtime validation or DFlash2 backend selection failed')
    result = trace.full_context_trace(stdout, stderr, split=True)
    count, ms = ctx.one(stdout, r'^prefill\s+(\d+) tokens in ([0-9.]+) ms', 'standalone batched extent')
    require(int(count) == result['batched_rows'] and float(ms) > 0, 'standalone prefill extent differs')
    frames = re.split(r'(?m)(?=^strata prefill layer sweep:)', stderr)[1:]
    for placement, frame in zip(result['passes'], frames, strict=True):
        placement['kv_stage'] = physical.verify_kv(frame, placement['rows'], start=placement['start'])
    control = row['outcomes']['full-copy']['sweep_trace']
    control_digests = {int(layer): digest for layer, digest in control['tap']['layer_digests'].items()}
    changed = [layer for layer, digest in result['tap']['layer_digests'].items()
               if control_digests[layer] != digest]
    return dict(validation=proof, generated_ids=0, batched_rows=int(count), final_slot_consumed=True,
                observed_prefill_ms=float(ms), sweep_trace=result, changed_tap_layers=changed, speed_eligible=False)


def experiment():
    context = adapters.cloned_controller(physical, CONTEXT)
    context.THIS = THIS
    context.checks = SimpleNamespace(**vars(physical.checks))
    context.checks.KEY, context.checks.build = CHECKS, admitted_build
    context.PLAN = PLAN
    ctx = context.experiment(additional_full_cases=('full-split',), case_environment=case_environment)
    ctx.source_pins = adapters.pin_reader(ctx.source_pins, CONTROLLERS)
    standard_evidence = ctx.evidence

    def evidence(stdout, stderr, row, case, pid):
        if case['name'] == 'full-split':
            return split_full_evidence(ctx, stdout, stderr, row, pid)
        result = standard_evidence(stdout, stderr, row, case, pid)
        require(result['same_fixture_output_ids'] and 'strata prefill layer sweep:' not in stderr,
                'ordinary route or matched short handoff changed')
        if case['full']:
            result['sweep_trace'] = trace.full_context_trace(stdout, stderr, split=False)
        return result

    ctx.evidence = evidence
    return ctx


def main(mode, action):
    require(sys.executable == basis.reference.model.PYTHON and mode in ('fixtures', 'context'),
            'use the pinned interpreter and qualification mode')
    stages = checks.ORDER if mode == 'fixtures' else ('host', *ORDER)
    require(action in ('prepare', *stages), 'select one planned stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        if mode == 'fixtures':
            fixtures(action)
        else:
            ctx = experiment()
            ctx.prepare() if action == 'prepare' else ctx.run(action)


if __name__ == '__main__':
    main(*sys.argv[1:])
