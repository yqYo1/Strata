"""Measure device GDN commit intervals with matched wall-only controls."""

from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_decode_gdn_model_admission as admission
import decode_segment_envelopes as envelope


bank, build, prior, require = admission.bank, admission.build, admission.prior, admission.require
primary, validation = prior.primary, admission.validation
KEY = 'dflash2_decode_gdn_model_clocks_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
WORKLOAD = 'regular-code'
REQUEST, WIDTH, LIMIT = 5, 4, 1.10
ORDER = ('reference-wall', 'reference-device', 'state-only-device', 'state-only-wall')
PLAN = dict(order=list(ORDER), input_case=primary.continuation.INPUT_CASE, workloads=[WORKLOAD],
            request=REQUEST, width=WIDTH, local_and_request_overhead_limit=LIMIT,
            scope='Four independent processes on one Arc build. Keep the JIT prefill image and synchronous commit fixed. '
                  'Run the four original warmups and frozen 96K thinking-on code request in every process.',
            admission='Require real-model GDN admission. Compare device and wall-only observers for each commit '
                      'mode. Require matched work and sampled positions with both overhead ratios within 1.10x.',
            clocks='Measure the commit and first verifier segment that reads its state in four width-four '
                   'windows. Retain the commit interval, gap and dependent segment separately.',
            stop='Stop on source, runtime, route, ownership, output eligibility or driver fault. '
                 'Keep the predeclared observer outcomes. Use separate clean speed and context checks.')
RUNTIME = ('configuration', 'environment_template', 'ordinary_control', 'model_assets', 'dflash2_assets',
           'validated_dflash2_args', 'python_contract', 'python_selected', 'boot', 'driver',
           'runtime_manifest', 'native_validation_probe', 'template', 'selected_arm', 'expert_profile')
WORK = (*primary.continuation.WORK_FIELDS, 'request_sha256', 'output_sha256', 'reasoning_sha256')
SELECTORS = (admission.SELECTOR, admission.AUDIT, admission.COMMIT_CLOCKS, admission.SEGMENT_CLOCKS)


def require_capture_policy(env):
    require(env.get('STRATA_SYCL_VERIFY_NATIVE_CAPTURE') == '0' and env.get('STRATA_COMMIT_SYNC') == '1',
            'keep ordinary capture and synchronous commit from the measured comparison')


def baseline(workloads=(WORKLOAD,)):
    native = bank.previous.read(build.ROOT / 'record.json')
    build.check(native)
    proof = validation.committed(bank.RESULT, (admission.KEY,))
    ref = admission.checked_reference(native)
    identity = bank.signature(bank.builder.compact(native))
    require(prior.context.closed(native, 'built') and prior.context.closed(proof, 'closed')
            and proof['native_source_commit'] == native['native_source_commit']
            and proof['build_sha256'] == identity and tuple(proof['outcomes']) == admission.ORDER
            and all(p['passed'] and p['ownership_closed'] and p['native_exit_code'] == 0 and not p['fresh_faults']
                    for p in proof['outcomes'].values())
            and all(proof[k] == ref[k] for k in ('boot', 'driver', 'runtime_manifest'))
            and all(proof['cases'][arm]['artifact'] == native['binaries']['strata'] for arm in admission.ORDER[1:]),
            'require the closed GDN admission on the exact build and runtime')
    return dict({key: ref[key] for key in RUNTIME},
                binary=native['binaries']['strata'], native_source_commit=native['native_source_commit'],
                native_build_sha256=identity, gdn_admission_sha256=bank.signature(proof),
                request_identities={name: ref['request_identities'][name] for name in workloads})


def model_routes(text, samples, workloads, *, state_only, expert_profile):
    require(tuple(s.get('workload') for s in samples) == (None,) * 4 + workloads
            and (admission.CAPTURE in text) == state_only
            and 'strata verify: GDN commit phase=' not in text, 'unexpected workload or GDN observation mode')
    profiles = primary.continuation.standard.profiles
    report = primary.routes(text, samples, 'dflash2', workloads=workloads,
                            profile_check=lambda log: profiles.check_profile_startup(
                                log, 'original', path=expert_profile))
    headers = list(re.finditer(primary.footer.HEADER, text, re.M))
    for i, sample in enumerate(samples[4:], start=4):
        prior.timing.check_image(text[headers[i - 1].end():headers[i].start()], 'control', 1)
        require(sample['read_tokens'] + sample['generated_tokens'] + WIDTH < 262144,
                'the frozen workload must stay clear of the physical final-slot route')
    return report


def routes(text, samples, arm):
    device = arm.endswith('-device')
    state_only = arm.startswith('state-only-')
    profile = bank.previous.read(ROOT / 'record.json')['expert_profile']['path']
    report = model_routes(text, samples, (WORKLOAD,), state_only=state_only, expert_profile=profile)
    lines = text.splitlines()
    wall = envelope.checked_window_walls(lines, REQUEST, device, WIDTH)
    output = dict(positions=list(wall), wall_ns=list(wall.values()))
    if device:
        segments = envelope.summarize(lines, REQUEST)
        commits = envelope.gdn_commit_transitions(lines, REQUEST, state_only=state_only)
        require(list(wall) == [sample['position'] for sample in commits] ==
                [sample['position'] for sample in segments], 'commit, verifier and wall positions differ')
        output['commit_transitions'] = commits
    else:
        require(not any(s.startswith((envelope.PREFIX, envelope.GDN_PREFIX)) for s in lines),
                'unexpected device-clock evidence from the wall-only observer')
    report[WORKLOAD]['commit_observation'] = output
    return report


def decision(processes):
    require(tuple(row['arm'] for row in processes) == ORDER
            and len({(row['native_identity']['pid'], row['native_identity']['start_ticks'])
                     for row in processes}) == len(ORDER)
            and all(row['passed'] and row['complete'] and row['ownership_closed']
                    and row['native_exit_code'] == 0 and not row['fresh_faults'] for row in processes),
            'require four independent closed attribution processes')
    work = []
    for row in processes:
        sample, = [s for s in row['evidence']['samples'] if s.get('workload') == WORKLOAD]
        route = row['routes'][WORKLOAD]
        work.append(([sample[k] for k in WORK], [route[k] for k in prior.previous.PREFILL_WORK],
                     route['expert_work']))
    matched = all(entry == work[0] for entry in work)
    arms = {p['arm']: p for p in processes}
    checks, transitions = {}, {}
    for mode in ('reference', 'state-only'):
        wall, device = (arms[f'{mode}-{style}'] for style in ('wall', 'device'))
        base, prof = (p['routes'][WORKLOAD]['commit_observation'] for p in (wall, device))
        positions = base['positions'] == prof['positions']
        local = envelope.compare_windows(
            dict(zip(prof['positions'], prof['wall_ns'], strict=True)),
            dict(zip(base['positions'], base['wall_ns'], strict=True))) if positions else None
        whole = wall['evidence']['decode_rates'][WORKLOAD] / device['evidence']['decode_rates'][WORKLOAD]
        checks[mode] = dict(matched_positions=positions, local_overhead=local,
                            observed_over_wall_decode_time_per_token=whole,
                            eligible=bool(matched and positions and local['within_ten_percent']
                                          and 1 / LIMIT <= whole <= LIMIT))
        transitions[mode] = [(t['predecessor'], t['kept'], t['position']) for t in prof['commit_transitions']]
    same_transitions = transitions['reference'] == transitions['state-only']
    return dict(matched_model_work=matched, observer_brackets=checks,
                matched_device_transitions=same_transitions,
                attribution_eligible=same_transitions and all(r['eligible'] for r in checks.values()),
                model_speed_qualified=False, hardware_saturation_qualified=False, adopted=False)


def experiment():
    ctx = primary.experiment()
    base_pins, base_env, base_command, base_current = ctx.pins, ctx.environment, ctx.command, ctx.current
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.baseline, ctx.protocol, ctx.routes = baseline, PLAN, routes
    ctx.command = lambda plan: [*base_command(plan), '--long-generation-workload', WORKLOAD]

    def environment(row, plan):
        env = base_env(row, plan)
        require(plan['arm'] in ORDER and not any(k in env for k in (*SELECTORS, prior.timing.PAIRED_ENV_SELECTOR)),
                'another commit, segment or image observer is enabled')
        require_capture_policy(env)
        device = plan['arm'].endswith('-device')
        env.update({prior.timing.PAIRED_ENV_SELECTOR: '0',
                    admission.SELECTOR: str(int(plan['arm'].startswith('state-only-'))),
                    admission.SEGMENT_CLOCKS: str(REQUEST) if device else f'wall:{REQUEST}'})
        if device:
            env[admission.COMMIT_CLOCKS] = '1'
        return env

    def current(row):
        envs = [{k: v.replace(p['root'], '<process>') for k, v in environment(row, p).items()
                 if k not in SELECTORS} for p in row['plans']]
        require(len(envs) == len(ORDER) and all(e == envs[0] for e in envs),
                'another native launch setting differs')
        return base_current(row)

    def pins(revision):
        values = base_pins(revision)
        for name in (THIS, admission.THIS, build.THIS, prior.THIS, 'bench/sycl/decode_segment_envelopes.py',
                     'bench/sycl/decode_segment_clocks.py'):
            path = bank.P / name
            require(path.read_bytes() == validation.git('show', revision + ':' + name),
                    'commit the exact clock comparison input: ' + name)
            values[name] = bank.sha(path)
        return values

    def read_complete(root, workload_id):
        evidence = primary.continuation.read_complete_suite(root, workload_id, workloads=(WORKLOAD,))
        frozen = bank.previous.read(ROOT / 'record.json')['request_identities']
        require(prior.request_identities(evidence['samples']) == frozen, 'the timed request differs from its control')
        return evidence

    ctx.environment, ctx.current, ctx.pins = environment, current, pins
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = read_complete, decision
    return ctx


if __name__ == '__main__':
    primary.clock.main(experiment())
