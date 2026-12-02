"""Screen DFlash2 draft acceptance on the existing 96K prose task."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_primary_continuation as primary
import dflash2_prefill_dual_aot_continuation as dual


bank, basis, require = primary.bank, primary.basis, primary.require
continuation = primary.continuation
client = continuation.suite.official.d.client
KEY = 'dflash2_sampled_continuation_v1'
TWO_PASS_KEY = 'dflash2_two_pass_sampled_continuation_v1'
DUAL_JIT_KEY = 'dflash2_dual_jit_sampled_continuation_v1'
THIS = str(Path(__file__).resolve().relative_to(bank.P))
ORDER = ('sampled-prose',)
WORKLOADS = ('varied-prose',)
SEED = 1
SAMPLING = client.long_generation.sampling_plan('qwen-thinking', SEED)
PLAN = dict(primary.PLAN, order=list(ORDER), sampling=SAMPLING,
    scope='One independent process on the retained DFlash2 engine. Use the existing 96K prose task and warmups '
          'with thinking enabled and the Qwen sampling profile with a fixed seed.',
    evidence='Check the actual native long-prefill route and reconcile the client and engine counts. '
             'Screen draft acceptance against the existing 40 percent weak-case band.',
    stop='Stop on the first source, runtime, workload, route, ownership or validation failure. '
         'A successful sample only screens the workload. Qualification needs repeated independent processes.')
TWO_PASS_PLAN = dict(PLAN,
    scope='Screen the fixed seed-1 96K prose workload on the exact repaired JIT reference used in the '
          'near-capacity JIT/AOT pair. Keep thinking and the same four warmups, providers and decode settings.',
    admission='Use the repaired JIT image, its own full-context, RESTORE and STOP receipts, and the '
              'settings from the sealed 96K JIT continuation. The sampled draft class has its own evidence.')
DUAL_JIT_PLAN = dict(PLAN,
    scope='Screen the fixed seed-1 thinking-on 96K prose workload on the current dual-image executable '
          'with its JIT prefill selection, four warmups and measured expert placement.',
    admission='Use the same-build physical context, RESTORE and STOP receipts and the closed JIT launch '
              'settings. Match the original fresh input extent and verify the executed JIT route.')


def command(plan):
    return [*continuation.command(plan), '--long-generation-workload', WORKLOADS[0],
            '--long-generation-sampling', SAMPLING['profile'], '--long-generation-seed', str(SEED)]


def read_complete_suite(root, workload_id):
    evidence = continuation.read_complete_suite(root, workload_id, workloads=WORKLOADS)
    path, = (root / 'bench').glob('*/results.json')
    result = bank.previous.read(path)
    require(result['params']['long_generation_sampling']
            == result['comparison_identity']['long_generation_sampling']
            == result['results']['long_generation']['sampling'] == SAMPLING,
            'the recorded sampling profile or fixed seed changed')
    return dict(evidence, sampling=SAMPLING)


def decision(processes):
    process, = processes
    require(process['arm'] == ORDER[0] and process['passed'] and process['complete']
            and process['ownership_closed'] and process['native_exit_code'] == 0 and not process['fresh_faults'],
            'require one normal sampled DFlash2 process')
    sample, = [s for s in process['evidence']['samples'] if s.get('workload') == WORKLOADS[0]]
    require(sample['controller_eligible'] and process['evidence']['sampling'] == SAMPLING,
            'the sustained sampled request must qualify for agreement accounting')
    accepted, offered = sample['drafts_accepted'], sample['drafts_offered']
    return dict(read_tokens=sample['read_tokens'], generated_tokens=sample['generated_tokens'],
                accepted=accepted, offered=offered, acceptance=accepted / offered,
                weak_band_screen=5 * accepted <= 2 * offered, weak_case_confirmed=False,
                prefill_tps=sample['prompt_tps'], ttft_s=sample['ttft_s'],
                decode_tps=process['evidence']['decode_rates'][WORKLOADS[0]],
                comparison_qualified=False, adopted=False)


def two_pass_baseline(context, widths):
    reference, runtime = widths.jit_workload_reference()
    physical = context.experiment()
    native, _, identity = physical.runtime()
    cases = basis.validation.committed(bank.RESULT, (context.KEY,))
    require(primary.retained.closed(cases, 'closed')
            and cases == physical.compact(bank.previous.read(context.ROOT / 'record.json'))
            and cases['binary'] == native['binaries']['strata'] == reference['binary']
            and cases['diagnostic'] == native['binaries']['strata_full_context_diagnostic']
            and cases['build_sha256'] == identity == reference['native_build_sha256']
            and cases['native_source_commit'] == native['native_source_commit'] == reference['native_source_commit']
            and tuple(cases['outcomes']) == context.ORDER
            and all(case['complete'] and case['passed'] and case['ownership_closed']
                    and case['native_exit_code'] == 0 and not case['fresh_faults']
                    for case in cases['outcomes'].values())
            and all(native[key] == runtime[key] for key in ('driver', 'native_validation_probe')),
            'require the repaired JIT continuation and its same-build physical context, RESTORE and STOP')
    return dict(runtime, binary=reference['binary'], native_source_commit=reference['native_source_commit'],
                native_build_sha256=identity, jit_context_sha256=bank.signature(cases),
                jit_continuation_commit=widths.build.EVIDENCE)


def experiment(mode='primary'):
    require(mode in ('primary', 'two-pass', 'dual-jit'), 'choose a sampled reference')
    ctx = dual.jit_experiment() if mode == 'dual-jit' else primary.experiment()
    controllers = (THIS,)
    if mode == 'two-pass':
        import dflash2_decode_width_clocks as widths
        import dflash2_prefill_owned_kv_stage_context as context

        ctx.baseline = lambda: two_pass_baseline(context, widths)
        controllers += (widths.THIS, widths.build.THIS, widths.clocks.THIS, context.THIS,
                        context.physical.THIS, context.aligned.THIS, context.admission.THIS,
                        context.repaired.THIS)
        key, plan = TWO_PASS_KEY, TWO_PASS_PLAN
    elif mode == 'dual-jit':
        key, plan = DUAL_JIT_KEY, DUAL_JIT_PLAN
    else:
        key, plan = KEY, PLAN
    base_pins = ctx.pins
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = bank.B / key.replace('_', '-'), key, THIS, ORDER
    ctx.command, ctx.protocol = command, plan
    ctx.routes = lambda log, samples, _arm: primary.routes(log, samples, 'dflash2', workloads=WORKLOADS)
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = read_complete_suite, decision
    if mode == 'dual-jit':
        base_reader = ctx.evidence_reader.read_complete_suite

        def routes(log, samples, _arm):
            record = bank.previous.read(ctx.ROOT / 'record.json')
            return dual.jit_routes(log, samples, WORKLOADS, record['expert_ranking'])

        def read_dual(root, workload_id):
            evidence = base_reader(root, workload_id)
            record = bank.previous.read(ctx.ROOT / 'record.json')
            sample, = [s for s in evidence['samples'] if s.get('workload') == WORKLOADS[0]]
            require(sample['read_tokens'] == record['request_identities'][WORKLOADS[0]][1],
                    'actual sampled input extent changed')
            return evidence

        ctx.routes, ctx.evidence_reader.read_complete_suite = routes, read_dual

    def pins(revision):
        values = base_pins(revision)
        for name in controllers:
            file = bank.P / name
            require(file.read_bytes() == basis.validation.git('show', revision + ':' + name),
                    'commit the sampled continuation input: ' + name)
            values[name] = bank.sha(file)
        return values

    ctx.pins = pins
    return ctx


if __name__ == '__main__':
    mode = sys.argv.pop(1) if sys.argv[1:2] in (['two-pass'], ['dual-jit']) else 'primary'
    primary.clock.main(experiment(mode))
