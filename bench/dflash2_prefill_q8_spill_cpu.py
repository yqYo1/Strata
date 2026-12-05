"""Measure caller work around Q8 prefill residual spill on the retained image."""

from pathlib import Path
from statistics import median
import sys

sys.dont_write_bytecode = True
import bench_engine
import dflash2_prefill_q8_handoff_memory as handoff


bank, clock, clean, require = handoff.bank, handoff.clock, handoff.clean, handoff.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
CPU_READER = Path(bench_engine.__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_q8_spill_cpu_v1'
ROOT = bank.B / KEY.replace('_', '-')
PROFILE = 'STRATA_PREFILL_CPU_WAIT_PROFILE'
ROW_BYTES = 20480
LAYER_BOUNDARIES = 47
PADDED_HOST_ROWS = 151679
OVERHEAD = 1.15
WAIT_REGIONS = ('compute', 'transfer', 'event', 'compat', 'direct')
HOST_REGIONS = ('source_copy', 'host_group', 'gemm_submit', 'route_exchange', 'upload_submit',
                'residual_input_host', 'residual_store_host')
HOST_CLOCKS = ('cpu_s', 'wall_s', 'outside_wait_cpu_s', 'outside_wait_wall_s')
CLOCKS = ('prompt_ms', 'ttft_s')
PLAN = dict(order=list(handoff.ORDER), read=clean.timing.READ, workload=handoff.WORKLOAD,
    context=clean.PLAN['context'], profile=PROFILE, observer_factor=OVERHEAD,
    scope='Replay the same 233600-token thinking code request and four warmups on each storage layout. '
          'Use only the existing caller CPU/wall observer and retain the frozen clean trials for baselines.',
    gates='Require the same native route and closed independent owner receipts. Verify one complete v4 '
          'caller CPU partition within each native prefill clock, including disjoint wait counts and times '
          'and the source-derived BF16 spill input and store counts.',
    decision='Interpret the partitions quantitatively only when clean code work matches within each layout '
             'and the prompt and TTFT ratios to the matching medians lie within 1/1.15 to 1.15. Retain '
             'other observations separately. Wrapper timings can include earlier queued work. The checked '
             'store drain is outside the store wrapper. Device service and wire bytes require separate evidence.')


def caller_clocks(frame, route, arm, prompt_ms):
    observed = bench_engine.extract_cpu_observers(frame, expected_version=4)
    wait, host = observed['wait'], observed['host']
    scope_wall = float(wait['wall_s'])
    require(0 < scope_wall <= prompt_ms / 1000 + 0.001,
            'the CPU observer is outside the native prefill clock')
    waits = {key: dict(count=int(wait[key + '_count']), cpu_s=float(wait[key + '_cpu_s']),
                      wall_s=float(wait[key + '_wall_s'])) for key in WAIT_REGIONS}
    require(sum(item['count'] for item in waits.values()) == int(wait['wait_count'])
            and all(abs(sum(item[unit] for item in waits.values()) - float(wait['wait_' + unit])) < 1e-7
                    for unit in ('cpu_s', 'wall_s'))
            and abs(float(wait['main_cpu_s']) - float(wait['wait_cpu_s']) - float(wait['outside_wait_cpu_s'])) < 1e-7,
            'whole-scope CPU or wait accounting differs from its partition')
    spill_bytes = sum(p['residual_host_bytes'] for p in route['passes'])
    host_rows, remainder = divmod(spill_bytes, ROW_BYTES)
    require(not remainder and host_rows == (PADDED_HOST_ROWS if arm == 'padded' else 0),
            'unexpected BF16 spill extent')
    block = clean.timing.CHUNK
    expected_calls = LAYER_BOUNDARIES * ((host_rows + block - 1) // block)
    for region in ('residual_input_host', 'residual_store_host'):
        require(int(host[region + '_count']) == expected_calls,
                'residual host-copy count differs from the executed extent: ' + region)
    regions = {}
    for region in HOST_REGIONS:
        clocks = {name: float(host[region + '_' + name]) for name in HOST_CLOCKS}
        regions[region] = dict(count=int(host[region + '_count']), **clocks)
    return dict(
        requested_residual_bytes_per_direction=LAYER_BOUNDARIES * spill_bytes,
        expected_calls_per_direction=expected_calls,
        scope={name: float(wait[name]) for name in
               ('wall_s', 'main_cpu_s', 'wait_cpu_s', 'wait_wall_s', 'outside_wait_cpu_s')},
        prefill_minus_observer_wall_s=prompt_ms / 1000 - scope_wall, waits=waits,
        unclassified={name: float(host['unclassified_' + name]) for name in ('cpu_s', 'wall_s')},
        host=regions)


def routes(text, samples, arm):
    route, frame = handoff.code_route(text, samples, arm)
    sample = samples[-1]
    require(len(samples) == 5 and sample['phase'] == handoff.PHASE,
            'the observed code request must follow the four standard warmups')
    return {handoff.WORKLOAD: dict(route, caller=caller_clocks(frame, route, arm, sample['prompt_ms']))}


def decision(processes, original):
    handoff.require_closed_pair(processes)
    comparisons = {}
    for process in processes:
        references = handoff.matching_clean_code(process, original)
        sample = process['evidence']['samples'][4]
        require(all(sample[key] > 0 for key in CLOCKS), 'invalid observed prefill clock')
        medians = {}
        if references:
            medians = {key: median(p['evidence']['samples'][4][key] for p in references) for key in CLOCKS}
            require(all(value > 0 for value in medians.values()), 'invalid median clean clock')
        ratios = {key: sample[key] / value for key, value in medians.items()}
        comparisons[process['arm']] = dict(matching_clean_processes=[p['index'] for p in references],
            observed_over_clean_median=ratios, eligible=bool(ratios) and
            all(1 / OVERHEAD <= ratio <= OVERHEAD for ratio in ratios.values()))
    return dict(comparisons=comparisons, caller_attribution_eligible=all(
        row['eligible'] for row in comparisons.values()), device_service_qualified=False,
        clean_speed_qualified=False, adopted=False)


def experiment():
    ctx, original = handoff.code_experiment()
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, handoff.ORDER
    ctx.protocol, ctx.routes = PLAN, routes
    environment = ctx.environment

    def observed_environment(row, plan):
        env = environment(row, plan)
        require(all(name not in env for name in (PROFILE, *handoff.OBSERVERS)),
                'an observer is already enabled on the reference')
        return dict(env, **{PROFILE: '1'})

    ctx.environment = observed_environment
    ctx.pins = clean.timing.legacy.sweep.adapters.pin_reader(ctx.pins, (THIS, CPU_READER))
    ctx.evidence_reader.decide = lambda processes: decision(processes, original)
    return ctx


if __name__ == '__main__':
    clock.main(experiment())
