"""Screen operating conditions on the measured 96K DFlash2 code workload."""

import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_dual_aot_continuation as prior
import client_resources
import hardware_conditions


bank, basis, primary, require = prior.bank, prior.basis, prior.primary, prior.require
KEY = 'dflash2_decode_conditions_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
READER = Path(hardware_conditions.__file__).resolve()
SOURCES = (THIS, str(READER.relative_to(bank.P)),
           str(Path(client_resources.__file__).resolve().relative_to(bank.P)))
WORKLOAD = 'regular-code'
ORDER = ('clean-before', 'observed', 'clean-after')
INTERVAL, SECONDS, LIMIT = 2, 900, 1.05
PLAN = dict(order=list(ORDER), request=WORKLOAD, seconds=SECONDS, interval=INTERVAL,
            scope='Three independent processes on the same dual-image Arc executable with JIT prefill. '
                  'Hold the measured expert map, commit policy, four warmups and 96K thinking request fixed.',
            observer='Only the middle process has a passive hardware reader. Summarize samples wholly '
                     'within the client prefill and generation intervals, with minimum 90 percent '
                     'generation coverage. Retain the CPU and GPU conditions and missing measurements.',
            decision='Require matching native route, request, output, reasoning, drafts and expert work. '
                     'Require prompt, TTFT and decode time ratios within 1.05x in both directions '
                     'against each control before using the observed conditions.',
            limits='This is an observer bracket. CPU frequency is the kernel-reported value, DRM activity '
                   'and pressure are sampled signals, and physical bandwidth and causal attribution remain open.',
            stop='Stop on identity, ownership, validation, route, collector coverage or driver failure. '
                 'Keep each eligible workload sample and all speed ratios.')


def baseline():
    ref = bank.previous.read(prior.ROOT / 'record.json')
    require(prior.context.closed(ref, 'closed') and prior.experiment().compact(ref)
            == basis.validation.committed(bank.RESULT, (prior.KEY,)), 'finish the closed dual-image cohort')
    base = prior.baseline()
    require(all(ref[k] == v for k, v in base.items())
            and bank.signature(prior.experiment().environment(ref, ref['plans'][0]))
                == ref['plans'][0]['environment_sha256'],
            'require the measured JIT executable, request and environment')
    args = base['validated_dflash2_args']
    require(args.count('--expert-profile') == 1, 'require the measured expert ranking')
    ranking = Path(args[args.index('--expert-profile') + 1])
    digest = ref['sources']['data/expert-profile.bin']
    require(ranking.is_absolute() and bank.sha(ranking) == digest,
            'the frozen expert ranking changed')
    return dict(base, comparison_sha256=bank.signature(prior.experiment().compact(ref)),
                expert_ranking=str(ranking), expert_ranking_sha256=digest)


def summarize(root, sample):
    path = root / 'client-resources.jsonl'
    end = bank.previous.read(root / 'engine-exit.json')
    require(end['exit_code'] == end['resource_collector_exit_code'] == 0
            and end['resource_collector']['sid'] == end['native']['sid']
            and 0 < path.stat().st_size <= 32 << 20, 'require a closed owned passive reader')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    plan = bank.previous.read(ROOT / 'record.json')
    interval = sample['client_interval']
    resources = client_resources.summarize_capture(rows, end['native'], plan['boot'], interval)
    require(rows[0]['interval'] == INTERVAL and rows[0]['seconds'] == SECONDS,
            'observer cadence differs from the committed plan')
    phases = {}
    for name, phase, lower, upper in (
        ('prefill', 'before_first_output', 'request_begin_monotonic_ns', 'first_output_monotonic_ns'),
        ('generation', 'after_first_output', 'first_output_monotonic_ns', 'request_end_monotonic_ns'),
    ):
        clocks = resources[phase]
        wall = (interval[upper] - interval[lower]) / 1e9
        coverage = clocks['contained_CPU_wall_seconds'] / wall
        if name == 'generation':
            require(.90 <= coverage <= 1, 'insufficient generation coverage')
        conditions = hardware_conditions.summarize(rows, interval[lower], interval[upper])
        phases[name] = dict(
            coverage=coverage, scheduled_cpu_seconds=clocks['process_cpu_seconds'], drm_engines=clocks['engines'],
            frequency_and_throttle={k: v for k, v in conditions['gauges'].items()
                                    if k.endswith(('/act_freq', '/cur_freq', '/scaling_cur_freq',
                                                   '/throttle/status')) or k.startswith('gpu/temp')},
            throttle_reasons={k: v for k, v in conditions['text'].items() if k.endswith('/throttle/reasons')},
            host_counters=conditions['host_counters'], errors=conditions['errors'],
            reader_wall_sum_ms=conditions['reader_wall_sum_ms'], maximum_reader_ms=conditions['maximum_reader_ms'])
    return dict(native_identity=end['native'], phases=phases)


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks'])
                     for p in processes}) == len(ORDER)
            and all(p['passed'] and p['complete'] and p['ownership_closed']
                    and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in processes),
            'require three independent closed code requests')
    evidence = [p['evidence'] for p in processes]
    requests = [next(s for s in e['samples'] if s.get('workload') == WORKLOAD) for e in evidence]
    require('resource_observation' not in evidence[0] and 'resource_observation' not in evidence[2]
            and evidence[1]['resource_observation']['native_identity'] == processes[1]['native_identity'],
            'collector and controlled native owner differ')
    fields = (*primary.continuation.WORK_FIELDS, 'request_sha256', 'output_sha256', 'reasoning_sha256')
    work = [[s[k] for k in fields] for s in requests]
    routes = [p['routes'][WORKLOAD] for p in processes]
    route_work = [[r[k] for k in (*prior.previous.PREFILL_WORK, 'expert_work')] for r in routes]
    matched = work[0] == work[1] == work[2] and route_work[0] == route_work[1] == route_work[2]
    ratios = {k: [requests[1][k] / requests[i][k] for i in (0, 2)]
              for k in ('prompt_ms', 'ttft_s', 'decode_ms')}
    return dict(matched_work=matched, observed_over_clean=ratios,
                observer_gate=matched and all(1 / LIMIT <= ratio <= LIMIT
                                              for values in ratios.values() for ratio in values),
                physical_saturation_qualified=False, adopted=False)


def checked_route(text, samples, ranking):
    profiles = primary.continuation.standard.profiles
    checked = primary.routes(text, samples, 'dflash2', workloads=(WORKLOAD,),
                             profile_check=lambda log: profiles.check_profile_startup(log, 'original', path=ranking))
    headers = list(re.finditer(primary.footer.HEADER, text, re.M))
    prior.timing.check_image(text[headers[-2].end():headers[-1].start()], 'control', 1)
    return checked


def experiment():
    measured = prior.experiment()
    ctx = primary.experiment()
    base_environment, base_pins = measured.environment, measured.pins
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.protocol, ctx.baseline = PLAN, baseline
    ctx.command = lambda plan: [*primary.continuation.command(plan), '--long-generation-workload', WORKLOAD]
    ctx.environment = lambda row, plan: base_environment(row, dict(plan, arm='control'))

    def pins(revision):
        values = base_pins(revision)
        for name in SOURCES:
            source = bank.P / name
            require(source.read_bytes() == basis.validation.git('show', revision + ':' + name),
                    'commit the exact conditions source: ' + name)
            values[name] = bank.sha(source)
        return values

    def collection(row, plan):
        if plan['arm'] == 'observed':
            return dict(source=dict(path=str(READER), sha256=row['sources'][SOURCES[1]]),
                        seconds=SECONDS, interval=INTERVAL)
        return None

    def read_complete(root, workload_id):
        evidence = primary.continuation.read_complete_suite(root, workload_id, workloads=(WORKLOAD,))
        sample, = [s for s in evidence['samples'] if 'workload' in s]
        row = bank.previous.read(ROOT / 'record.json')
        require(prior.request_identities(evidence['samples']) == {WORKLOAD: row['request_identities'][WORKLOAD]},
                'the observed request changed')
        if root == Path(row['plans'][1]['root']):
            evidence['resource_observation'] = summarize(root, sample)
        else:
            require(not (root / 'client-resources.jsonl').exists(), 'clean control collected hardware conditions')
        return evidence

    def routes(text, samples, _arm):
        ranking = bank.previous.read(ROOT / 'record.json')['expert_ranking']
        return checked_route(text, samples, ranking)

    ctx.pins, ctx.resource_collection, ctx.routes = pins, collection, routes
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = read_complete, decision
    return ctx


if __name__ == '__main__':
    primary.clock.main(experiment())
