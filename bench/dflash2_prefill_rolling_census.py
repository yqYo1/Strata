"""Count actual rotating uploads that follow a jointly fused MoE job."""

from bisect import bisect_right
import fcntl
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_rolling_census_build as build
import dflash2_prefill_two_pass_aot_speed as timing

bank, basis, require = build.bank, build.basis, build.require
KEY = 'dflash2_prefill_rolling_census_model_v2'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
MANIFEST = 'tests/data/native_experts/iq3_s.txt'
ORDER = ('observe',)
PREFIX = 'strata MoE rolling census: '
BIN_STARTS = (2334, 4096, 6000, 6640, 8192)
CAPACITY = 85196800
PLAN = dict(timing.PLAN, order=list(ORDER),
    prior_attempt='6505e0c51',
    scope='Use the repaired JIT image with only the compiled host observer. Replay the four ordinary '
          'warmups and the two exact 253,919-token requests. Preserve borrow, direct Attention output, '
          'stock demand uploads, DFlash2 handoff and the safety envelope. Keep first and warm scopes.',
    decision='Join predecessor rows and actual GU/Down dispatch to the next accepted rotating ticket. '
             'Check every layer and count against the measured pass uploads and payload. This records '
             'scheduling opportunity only. Do not use observer clocks as clean model throughput.')


def baseline():
    native = bank.previous.read(build.ROOT / 'record.json')
    require(timing.build.legacy.retained.closed(native, 'built') and native['host_result']['passed'],
            'require the checked observer engine and host controls')
    build.context().check(native)
    speed = basis.validation.committed(bank.RESULT, (timing.KEY,))
    local = bank.previous.read(timing.ROOT / 'record.json')
    require(timing.basis.compact(local) == speed and native['preserved_images'] == speed['arms']
            and native['speed_evidence_sha256'] == bank.signature(speed), 'measured route or build changed')
    fields = ('configuration', 'environment_template', 'ordinary_control', 'model_assets', 'dflash2_assets',
              'validated_dflash2_args', 'python_contract', 'python_selected', 'boot', 'driver',
              'runtime_manifest', 'native_validation_probe', 'template', 'request_hashes',
              'frozen_prefill_work', 'frozen_warmup')
    image = dict(binary=native['binaries']['strata'], native_source_commit=native['native_source_commit'],
                 native_build_sha256=bank.signature(bank.builder.compact(native)))
    return dict({key: local[key] for key in fields} | image, arms={'observe': image},
                reference_speed_sha256=bank.signature(speed))


def environment(row, plan):
    return dict(timing.environment(row, plan), STRATA_SYCL_PREFILL_MOE_ROLLING_CENSUS='1',
                STRATA_SYCL_PREFILL_MOE_CENSUS='0')


def layer_census(row, layer, expected, model):
    fields = ('version', 'layer', 'first_row', 'rows', 'gu_type', 'down_type', 'blob_bytes',
              'slots', 'permanent_uploads', 'rotating_uploads', 'cache_hits', 'no_predecessor',
              'other_predecessor')
    require(all(type(row.get(k)) is int and row[k] >= 0 for k in fields), 'bad rolling census fields')
    # The resident MoE window starts at zero within each physical pass.
    require((row['version'], row['layer'], row['first_row'], row['rows']) ==
            (1, layer, 0, expected['rows']) and row['final_drain'] == 'checked',
            'missing, reordered or undrained rolling census layer')
    gu, down, payload = model[layer]
    require((row['gu_type'], row['down_type'], row['blob_bytes']) == (gu, down, payload)
            and row['slots'] == CAPACITY // payload and row['permanent_uploads'] < row['slots']
            and row['permanent_uploads'] + row['rotating_uploads'] + row['cache_hits'] in range(1, 513)
            and row['no_predecessor'] in (0, 1) and row['cache_hits'] == 0,
            'measured packed format, placement or ticket counts differ')
    hist = row['fused_predecessor_rows']
    require(isinstance(hist, list) and all(isinstance(v, list) and len(v) == 2
            and all(type(x) is int for x in v) and BIN_STARTS[0] <= v[0] <= 8192 and v[1] > 0
            for v in hist), 'invalid fused predecessor geometry')
    sizes = [n for n, _ in hist]
    require(sizes == sorted(set(sizes)) and sum(c for _, c in hist) + row['no_predecessor'] +
            row['other_predecessor'] == row['rotating_uploads'], 'rolling upload work does not conserve')
    return (gu, down, payload), hist


def census(text, passes):
    model = {}
    for line in (bank.P / MANIFEST).read_text().splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        layer, gu, down, _, payload = map(int, line.split()[:5])
        require(layer not in model and payload > 0, 'invalid expert manifest')
        model[layer] = (gu, down, payload)
    require(set(model) == set(range(48)), 'expert manifest must cover the 48 physical layers')
    # Use the same physical pass boundaries as the absolute route validator.
    prefix, *frames = re.split(r'(?m)(?=^strata MoE split admission:)', text)
    require(len(frames) == len(passes) == 2
            and not any(line.startswith(PREFIX) for line in prefix.splitlines()),
            'need both physical census passes with no records outside them')
    result = []
    for frame, expected in zip(frames, passes, strict=True):
        rows = [json.loads(line[len(PREFIX):]) for line in frame.splitlines() if line.startswith(PREFIX)]
        require(len(rows) == 48, 'need one census per physical layer')
        groups = {}
        totals = dict(permanent=0, rotating=0, no_predecessor=0, other_predecessor=0)
        byte_count = 0
        exact = 0
        for layer, row in enumerate(rows):
            fmt, hist = layer_census(row, layer, expected, model)
            bins = groups.setdefault(fmt, [0] * len(BIN_STARTS))
            for width, n in hist:
                bins[bisect_right(BIN_STARTS, width) - 1] += n
                exact += n * (width == 6640 and fmt == (22, 20, 1971200))
            for k in ('permanent', 'rotating'):
                totals[k] += row[k + '_uploads']
            for k in ('no_predecessor', 'other_predecessor'):
                totals[k] += row[k]
            byte_count += (row['permanent_uploads'] + row['rotating_uploads']) * fmt[2]
        require(totals['rotating'] + totals['permanent'] == expected['expert_uploads']
                and byte_count == expected['requested_H2D_bytes'], 'census differs from the real upload footer')
        result.append(dict(start=expected['start'], rows=expected['rows'], **totals,
                           rows_and_payload=[[*fmt, *bins] for fmt, bins in sorted(groups.items())],
                           exact_fixture_matches=exact))
    return dict(bin_starts=list(BIN_STARTS), columns=['gu_type', 'down_type', 'blob_bytes', 'bins...'],
                passes=result)


def decision(processes):
    p, = processes
    require(p['passed'] and p['complete'] and p['ownership_closed'] and not p['fresh_faults']
            and not p['clean_speed'] and len(p['routes']) == 2, 'require a closed diagnostic process')
    return dict(geometry_verified=True, clean_speed_qualified=False,
                joint_fused_rotating_copies=[sum(sum(sum(fmt[3:]) for fmt in stage['rows_and_payload'])
                                                 for stage in r['rolling_census']['passes']) for r in p['routes']])


def experiment():
    parent = basis.core.source.device.load_module('rolling_census_timing', timing.__file__)
    parent.KEY, parent.ROOT, parent.PLAN = KEY, ROOT, PLAN
    parent.baseline, parent.environment, parent.decision = baseline, environment, decision
    ctx = parent.experiment()
    ctx.THIS, ctx.ORDER = THIS, ORDER
    ctx.pins = timing.sweep.sweep.adapters.pin_reader(ctx.pins, (THIS, timing.THIS, build.THIS, MANIFEST))
    base_route, base_after = ctx.request_route, ctx.after_execution
    comparable = ctx.prefill_work

    def request_route(text, plan):
        route = base_route(text, plan)
        return dict(route, rolling_census=census(text, route['passes']))

    def after_execution(outcome, row, plan):
        base_after(outcome, row, plan)
        outcome['clean_speed'] = False

    ctx.request_route, ctx.after_execution = request_route, after_execution
    ctx.prefill_work = lambda route: comparable({key: v for key, v in route.items() if key != 'rolling_census'})
    return ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', 'host', 'run'),
            'choose one pinned rolling-census model stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        ctx = experiment()
        if action == 'prepare':
            ctx.prepare()
        elif action == 'host':
            basis.comparison.host(ctx)
        else:
            ctx.run(0)
