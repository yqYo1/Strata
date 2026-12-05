"""Compare sustained decode after selecting either prefill image at startup."""

from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_dual_aot_context as context
import dflash2_prefill_dual_aot_speed as timing
import dflash2_primary_continuation as primary
import dflash2_qsa_prefix_aot_continuation as previous


bank, basis, require = primary.bank, primary.basis, primary.require
KEY = 'dflash2_prefill_dual_aot_continuation_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORDER = previous.ORDER
WORKLOADS = primary.WORKLOADS
REFERENCE = 'dflash2_prefill_two_pass_aot_continuation_control_v1'
PLAN = dict(previous.TWO_PASS_PLAN,
    scope='Run the original thinking-enabled 96K code and prose requests after their four ordinary warmups. '
          'Use the same executable, compatible ordered-exp prefill, Attention input copies and fixed DFlash2 settings. '
          'Change only the prefill image selector before native startup.',
    admission='Require the closed dual-image near-capacity speed result and the full-slot, RAM RESTORE and STOP '
              'results on both selections of the exact build. Check the executed image in each long input.')


def request_identities(samples):
    return {s['workload']: [s['request_sha256'], s['read_tokens']] for s in samples if 'workload' in s}


def qualified_baseline(native, speed, digest, speed_sha):
    original = context.failed_control()
    require(context.same_build(original, native, digest, speed_sha), 'require the original JIT context build')
    proofs = {}
    for arm in timing.IMAGES:
        row = basis.validation.committed(bank.RESULT, (context.case_key(arm),))
        outcomes = row['outcomes']
        require(context.closed(row, 'closed') and context.same_build(row, native, digest, speed_sha)
                and row['selected_prefill_image'] == arm and tuple(outcomes) == context.case_order(arm)
                and row['stop_send_after_rows'] == context.STOP_SEND_ROWS
                and all(context.passed_case(item, arm) for item in outcomes.values()),
                'require same-build physical context and recovery for both images')
        if arm == 'control':
            require(row['original_context_sha256'] == bank.signature(original), 'original JIT context proof changed')
            outcomes = dict(original['outcomes'], **outcomes)
        full = [outcomes[name]['requests']['fill'] for name in ('fresh', 'parked')]
        cap = context.reference.physical.CAPACITY
        require(all(int(case['state']['L']) == case['prompt'] == cap and case['generated'] == 0 for case in full)
                and outcomes['parked']['requests']['restore-full']['snapshot']['result'] == 'PASS'
                and outcomes['stop']['cancelled']['retry_from_zero'], 'require a consumed final slot and recovered state')
        proofs[arm] = bank.signature([original, row]) if arm == 'control' else bank.signature(row)

    prior = basis.validation.committed(bank.RESULT, (REFERENCE,))
    workloads = [request_identities(p['evidence']['samples']) for p in prior['processes']]
    require(context.closed(prior, 'closed') and len(workloads) == 3 and tuple(workloads[0]) == WORKLOADS
            and all(w == workloads[0] for w in workloads), 'recover the original thinking-enabled 96K bodies')
    fields = ('configuration', 'environment_template', 'ordinary_control', 'model_assets', 'dflash2_assets',
              'validated_dflash2_args', 'python_contract', 'python_selected', 'boot', 'driver',
              'runtime_manifest', 'native_validation_probe', 'template')
    return dict({key: speed[key] for key in fields}, **speed['arms']['control'], selected_arm='retain',
                dual_speed_sha256=speed_sha, context_sha256=proofs, request_identities=workloads[0])


def baseline():
    return qualified_baseline(*timing.measured_build())


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(ORDER)
            and all(p['passed'] and p['complete'] and p['ownership_closed']
                    and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in processes),
            'require all six independent completed same-executable processes')
    result = previous.paired_workloads(processes)
    classify = primary.continuation.suite.official.d.client.long_generation.classify_pair
    classes = {
        arm: classify({name: dict(requests=[s for p in processes if p['arm'] == arm for s in p['evidence']['samples']
                                           if s.get('workload') == name])
                       for name in WORKLOADS}, len(ORDER) // 2)
        for arm in timing.IMAGES}
    return dict(workloads=result, draft_classes=classes, decode_preserved=all(r['decode_preserved'] for r in result.values()),
                sustained_70_all_aot=all(p['evidence']['decode_rates'][w] >= 70 for p in processes if p['arm'] == 'aot'
                                         for w in WORKLOADS), adopted=False)


def experiment():
    ctx = primary.experiment()
    inherited_environment, inherited_current = ctx.environment, ctx.current
    inherited_read = ctx.evidence_reader.read_complete_suite
    ctx.KEY, ctx.ROOT, ctx.THIS, ctx.ORDER, ctx.protocol = KEY, ROOT, THIS, ORDER, PLAN
    ctx.baseline = baseline

    def environment(row, plan):
        env = inherited_environment(row, plan)
        require(timing.PAIRED_ENV_SELECTOR not in env and plan['arm'] in timing.IMAGES,
                'select one prefill image in the otherwise fixed environment')
        return dict(env, **{timing.PAIRED_ENV_SELECTOR: str(int(plan['arm'] == 'aot'))})

    def current(row):
        normalized = [{k: v.replace(p['root'], '<process>') for k, v in environment(row, p).items()
                       if k != timing.PAIRED_ENV_SELECTOR} for p in row['plans']]
        require(all(env == normalized[0] for env in normalized), 'another native setting differs between arms')
        return inherited_current(row)

    def routes(text, samples, arm):
        checked = primary.routes(text, samples, 'dflash2')
        headers = list(re.finditer(primary.footer.HEADER, text, re.M))
        for i, sample in enumerate(samples):
            if 'workload' in sample:
                frame = text[headers[i - 1].end():headers[i].start()]
                timing.check_image(frame, arm, 1)
                checked[sample['workload']]['selected_prefill_image'] = arm
        return checked

    def read_complete(root, workload_id):
        evidence = inherited_read(root, workload_id)
        frozen = bank.previous.read(ROOT / 'record.json')['request_identities']
        require(request_identities(evidence['samples']) == frozen, 'the sustained request bytes or input extent changed')
        return evidence

    ctx.environment, ctx.current, ctx.routes = environment, current, routes
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = read_complete, decision
    ctx.pins = previous.context.pin_reader(ctx.pins, (THIS, previous.THIS, context.THIS, context.reference.THIS,
                                                     timing.THIS, timing.build.THIS, timing.paired.THIS))
    return ctx


def closed_jit_baseline():
    base = closed_jit_configuration()
    binary = base['binary']
    require(bank.sha(binary['path']) == binary['sha256'], 'retained JIT executable changed')
    return base


def closed_jit_configuration():
    """Recover the qualified runtime configuration and prompt identities from receipts."""
    row = bank.previous.read(ROOT / 'record.json')
    campaign = experiment()
    compact = campaign.compact(row)
    require(context.closed(row, 'closed')
            and compact == basis.validation.committed(bank.RESULT, (KEY,)),
            'finish and commit the dual-image cohort')
    base = qualified_baseline(*timing.measured_receipts())
    require(timing.build.builder.guards.driver_guard() == base['driver']
            and base['boot'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'retained driver or boot changed')
    manifest = base['runtime_manifest']
    providers = bank.previous.read(Path(manifest['path']))
    require(bank.sha(manifest['path']) == manifest['sha256'] and len(providers) == manifest['files']
            and all(bank.sha(path) == digest for path, digest in providers.items())
            and all(bank.sha(path) == digest for path, digest in base['dflash2_assets'].items()),
            'retained runtime provider or drafter asset changed')
    basis.comparison.shared.models.model_pins(base['configuration'], base['model_assets'], full=False)
    require(all(row[k] == v for k, v in base.items())
            and bank.signature(campaign.environment(row, row['plans'][0])) == row['plans'][0]['environment_sha256'],
            'require the measured JIT executable, request and environment')
    args = base['validated_dflash2_args']
    require(args.count('--expert-profile') == 1, 'require the measured expert ranking')
    ranking = Path(args[args.index('--expert-profile') + 1])
    digest = row['sources']['data/expert-profile.bin']
    require(ranking.is_absolute() and bank.sha(ranking) == digest, 'the frozen expert ranking changed')
    return dict(base, comparison_sha256=bank.signature(compact),
                expert_ranking=str(ranking), expert_ranking_sha256=digest)


def jit_profile(text, ranking):
    primary.continuation.standard.profiles.check_profile_startup(text, 'original', path=ranking)


def jit_routes(text, samples, workloads, ranking):
    checked = primary.routes(text, samples, 'dflash2', workloads=workloads,
                             profile_check=lambda log: jit_profile(log, ranking))
    headers = list(re.finditer(primary.footer.HEADER, text, re.M))
    for i, sample in enumerate(samples):
        if 'workload' in sample:
            timing.check_image(text[headers[i - 1].end():headers[i].start()], 'control', 1)
    return checked


def jit_experiment():
    measured = experiment()
    ctx = primary.experiment()
    ctx.baseline, ctx.pins = closed_jit_baseline, measured.pins
    ctx.environment = lambda row, plan: measured.environment(row, dict(plan, arm='control'))
    return ctx


if __name__ == '__main__':
    primary.clock.main(experiment())
