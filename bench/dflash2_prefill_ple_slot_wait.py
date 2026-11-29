"""Attribute whole-window PLE publication waits on the measured stock route."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_ple_horizon_cache as cache
import dflash2_prefill_ple_record_window_check as smoke
import dflash2_prefill_ple_slot_wait_summary as summary

grouped, phase = cache.grouped, cache.phase
bank, wait, require = grouped.bank, grouped.wait, grouped.require
validate, early = grouped.validate, grouped.early
load = bank.basis.core.source.device.load_module
THIS = str(Path(__file__).resolve().relative_to(bank.P))
PARSER = str(Path(summary.__file__).resolve().relative_to(bank.P))
KEY = 'dflash2_prefill_ple_slot_wait_v1'
BUILD_KEY = 'dflash2_prefill_ple_slot_wait_native_v1'
BUILD_ROOT = bank.B / BUILD_KEY.replace('_', '-')
TREE = BUILD_ROOT / 'source'
HOST_KEY = 'dflash2_prefill_ple_slot_wait_host_v1'
HOST_ROOT = BUILD_ROOT / 'host-fixture'
PREIMAGE = 'be65a4811e953e3299dea61e802d09c59071f025'
SOURCE_INPUTS = ('src/prefill/prefill.cpp', 'src/ngram/ple_reader.cpp',
                 'include/strata/ngram/prefill_record_reader.hpp')
SMOKE_KEYS = {'cancel': 'dflash2_prefill_ple_slot_wait_stop_v1',
              'direct': 'dflash2_prefill_ple_slot_wait_parity_v1'}
PROFILE = grouped.attribution.ple.SELECTOR
ORDER = ('clean', 'observed', 'observed', 'clean')
OVERHEAD_LIMIT = 0.05
MIN_LEASE_NS = 500_000_000
MIN_CALLER_MS = 1_000.0


def object_paths(build, directory):
    return sorted(Path(name).relative_to(directory / 'build').as_posix()
                  for name in build['actual_inputs']['objects'])


def build_inputs(revision):
    archived = bank.previous.read(grouped.BUILD_ROOT / 'record.json')
    committed = validate.committed(bank.RESULT, (grouped.BUILD_KEY,))
    require(wait.retained.closed(archived, 'built')
            and early.builder.compact(archived) == committed
            and archived['native_source_commit'] == PREIMAGE,
            'require the exact retained whole-window engine and receipt')

    stock = grouped.build_context()
    baseline = stock.inputs(PREIMAGE)
    fields, payload, _, _ = baseline
    require(fields['source_files'] == archived['source_files']
            and bank.stage.hashed(payload) == archived['source_files'],
            'recover all retained source inputs')
    stock.inputs = lambda _: baseline
    original = stock.check(archived)

    blobs = early.source.blobs
    before = dict(blobs(bank.P, PREIMAGE, SOURCE_INPUTS))
    overlay = dict(blobs(bank.P, revision, SOURCE_INPUTS))
    changed = early.source.git(bank.P, 'diff', '--no-renames', '--name-only',
                               PREIMAGE, revision).decode().splitlines()
    require(set(changed).intersection(payload) == set(SOURCE_INPUTS)
            and all(payload[p] == before[p] and overlay[p] != before[p] for p in SOURCE_INPUTS),
            'change only the three committed observer inputs')
    payload.update(overlay)

    paths = (*archived['controller_sources'], THIS, PARSER)
    controls = early.source.pin(bank.P, paths)['source_sha256']
    require(set(controls) == set(paths)
            and bank.stage.hashed(dict(blobs(bank.P, revision, paths))) == controls,
            'commit the exact build and benchmark controllers')
    old, new = str(grouped.BUILD_ROOT), str(BUILD_ROOT)
    recipe = archived['recipe']
    configure = [a.replace(old, new) for a in recipe['configure']]
    require(configure[2:5] == [str(TREE), '-B', str(BUILD_ROOT / 'build')]
            and recipe['targets'] == early.base_build.primary.TARGETS,
            'relocate only the source, output and private cache paths')

    prior = ('native_base_commit', 'foundation', 'external_inputs', 'build_tools',
             'driver', 'base_binary', 'base_build_sha256')
    fields = {k: archived[k] for k in prior}
    fields.update(
        source_commit=revision, native_source_commit=revision, overlay_commit=revision,
        source_files=bank.stage.hashed(payload), overlays=bank.stage.hashed(overlay),
        controller_sources=controls, whole_window_build_sha256=bank.signature(committed),
        rebuilt_object_paths_sha256=bank.signature(object_paths(archived, grouped.BUILD_ROOT)),
        recipe=dict(configure=configure, targets=recipe['targets'],
                    environment={k: v.replace(old, new) for k, v in recipe['environment'].items()}))
    return fields, payload, original, archived


def build_harness():
    fixture = load('ple_slot_wait_host_fixture', grouped.__file__)
    fixture.BUILD_ROOT, fixture.TREE, fixture.BUILD_KEY = BUILD_ROOT, TREE, BUILD_KEY
    fixture.HOST_ROOT, fixture.HOST_KEY = HOST_ROOT, HOST_KEY

    def inputs(revision):
        fields, payload, original, archived = build_inputs(revision)
        fields['host_fixture_recipe'] = fixture.host_recipe(
            fields['recipe']['configure'], original['toolchain'], fields['source_files'])
        return fields, payload, original, archived

    ctx = load('ple_slot_wait_native_build', early.base_build.__file__)
    ctx.KEY, ctx.ROOT, ctx.TREE, ctx.OVERLAYS = BUILD_KEY, BUILD_ROOT, TREE, SOURCE_INPUTS
    ctx.inputs = inputs
    existing_check = ctx.check

    def check(row, committed=True):
        original = existing_check(row, committed=committed)
        if row['stage'] == 'built':
            require(bank.signature(object_paths(row, BUILD_ROOT)) == row['rebuilt_object_paths_sha256'],
                    'rebuild the full translation-unit set after changing the template signature')
        return original

    def prepare():
        require(not BUILD_ROOT.exists() and BUILD_KEY not in validate.committed(bank.RESULT),
                'require a fresh diagnostic generation')
        revision = validate.git('rev-parse', 'HEAD').decode().strip()
        fields, payload, _, _ = inputs(revision)
        BUILD_ROOT.mkdir(mode=0o700)
        for name in ('owned', 'tmp', 'cache'):
            (BUILD_ROOT / name).mkdir(mode=0o700)
        for name, raw in payload.items():
            target = TREE / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        row = dict(fields, stage='prepared', commands=[], active=False, passed=False, complete=False,
                   ownership_closed=True,
                   scope='Stock whole-request PLE with optional lease, upload and queue observations.',
                   retention='Review after the diagnostic comparison or first failed gate.')
        check(row, committed=False)
        ctx.save(row)

    ctx.check, ctx.prepare = check, prepare
    fixture.build_context = lambda: ctx
    return ctx, fixture


def committed_native():
    ctx, fixture = build_harness()
    native = bank.previous.read(BUILD_ROOT / 'record.json')
    require(wait.retained.closed(native, 'built'), 'require the completed observer build')
    ctx.check(native)
    return native, fixture.checked_host(native)


def native_smoke(case, action):
    _, fixture = build_harness()
    key = SMOKE_KEYS[case]
    fixture.SMOKE_KEY = fixture.FULL_SMOKE_KEY = key
    controller = load('ple_slot_wait_native_check', smoke.__file__)
    controller.grouped = fixture
    harness, inputs = controller.experiment(case == 'direct')
    harness.ORDER = (case,)
    inspect = harness.inspect

    def inspect_observer(text, pid, plan, name, responses, reference):
        result = inspect(text, pid, plan, name, responses, reference)
        if name == 'direct':
            requests = list(harness.tap.taps.REQUEST.finditer(text))
            frame = text[requests[1].start():requests[2].start()]
            clocks = summary.summarize(frame, 122881)
            require(clocks['chunks'] == 15, 'observer missed the direct-writer window')
            result['slot_wait_clock_coverage'] = clocks['chunks']
        return result

    harness.inspect = inspect_observer
    require(action in ('prepare', 'run'), 'select a bounded native validation stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        root = harness.ROOT
        if action == 'prepare':
            require(not root.exists() and key not in validate.committed(bank.RESULT),
                    'require a fresh native smoke stage')
            revision = validate.git('rev-parse', 'HEAD').decode().strip()
            plan, *_ = inputs(revision)
            for name in ('cache', 'tmp'):
                (root / case / name).mkdir(parents=True, mode=0o700)
            harness.save(dict(plan=plan, stage='prepared', outcomes={}, active=False, complete=False,
                              passed=False, ownership_closed=True, speed_eligible=False))
            return
        row = bank.previous.read(root / 'record.json')
        require(row == validate.committed(bank.RESULT, (key,)) and not row['active']
                and row['ownership_closed'] and not row['outcomes'] and row['stage'] == 'prepared',
                'commit the initial same-build check before native execution')
        plan, reference, environments, requests, expected = inputs(row['plan']['source_commit'])
        require(row['plan'] == plan, 'the pinned native check inputs changed')
        harness.run(row, reference, case, environments[case], requests, expected)


def baseline():
    reference = cache.baseline(cache.horizon.experiment())
    native, host = committed_native()
    binary = native['binaries']['strata']
    identity = bank.signature(early.builder.compact(native))
    require(native['whole_window_build_sha256'] == reference['native_build_sha256'],
            'the observer must derive from the verified whole-window reader')
    smoke_hashes = {}
    for case, key in SMOKE_KEYS.items():
        check = validate.committed(bank.RESULT, (key,))
        require(wait.retained.closed(check, 'closed') and tuple(check['outcomes']) == (case,)
                and check['plan']['binary'] == binary and check['plan']['native_build_sha256'] == identity
                and check['plan']['host_fixture_sha256'] == host,
                'require completed native checks on this exact observer build')
        outcome = check['outcomes'][case]
        require(outcome['passed'] and outcome['complete'] and outcome['ownership_closed']
                and outcome['native_exit_code'] == 0 and not outcome['fresh_faults']
                and (case != 'direct' or outcome['slot_wait_clock_coverage'] == 15),
                'the validation or clock coverage failed')
        smoke_hashes[case] = bank.signature(check)
    return dict(reference, binary=binary, native_source_commit=native['native_source_commit'],
                native_build_sha256=identity, host_fixture_sha256=host, observer_checks=smoke_hashes,
                native_context_qualified=False)


def route(text, plan):
    phase.check_first_cache(text, 'stock', 1)
    require(phase.TICKET not in text, 'the per-ticket cache observer must stay off')
    prefix = 'strata prefill PLE record '
    labels = tuple(prefix + name + ': ' for name in ('queue', 'publisher', 'consumer clock', 'slot release'))
    normalized = ''.join(line for line in text.splitlines(keepends=True) if not line.startswith(labels))
    if plan['arm'] == 'clean':
        require(text == normalized, 'lease observer appeared in the clean arm')
        return grouped.clean_route(text, dict(plan, arm='full'))
    clocks = summary.summarize(text, plan['read'])
    require(not any(label in normalized for label in labels), 'unrecognized observer output')
    frame = grouped.route(normalized, dict(plan, arm='full'))
    exposed_ms = sum(row[0] for row in frame['consumer_ms'])
    require(abs(clocks['caller_exposed_ns'] / 1e6 - exposed_ms) <= 0.001 * clocks['chunks'],
            'monotonic consumer clocks differ from the enclosing PLE accounting')
    return dict(slot_wait=clocks, request_work=frame['request_work'],
                bank_upload_bytes=frame['bank_upload_bytes'], read_jobs=frame['read_jobs'],
                requested_read_bytes=frame['requested_read_bytes'],
                returned_read_bytes=frame['returned_read_bytes'])


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks'])
                     for p in processes}) == len(ORDER)
            and all(p['passed'] and p['complete'] and p['ownership_closed']
                    and p['native_exit_code'] == 0 and not p['fresh_faults']
                    and p['clean_speed'] == (p['arm'] == 'clean') for p in processes),
            'require two matched, independently closed process pairs')
    pairs = [grouped.request_time_ratios(processes[a], processes[b]) for a, b in ((0, 1), (3, 2))]
    overhead_bounded = all(abs(ratio - 1) <= OVERHEAD_LIMIT for p in pairs for ratio in p.values())
    first = [process['routes'][0]['slot_wait'] for process in processes[1:3]]
    observed = [row['publisher_wait_with_unissued_work_ns'] >= MIN_LEASE_NS
                and sum(c['caller_exposed_ns'] for c in row['per_chunk'][1:]) / 1e6 >= MIN_CALLER_MS
                for row in first]
    return dict(observer_over_clean_ratios=pairs, overhead_bounded=overhead_bounded,
                later_reads_opportunity=observed,
                experiment_with_split_producer=overhead_bounded and all(observed), adopted=False)


def experiment():
    local_cache = load('ple_slot_wait_timing', cache.__file__)
    local_cache.KEY = KEY
    local_cache.ROOT = bank.B / KEY.replace('_', '-')
    local_cache.ORDER = ORDER
    ctx = local_cache.experiment()
    stock_environment = ctx.environment

    def environment(row, plan):
        env = stock_environment(row, dict(plan, arm='stock'))
        require(env.get(PROFILE, '0') == '0' and env[grouped.SELECTOR] == 'all'
                and env[phase.SELECTOR] == '0', 'require the stock whole-window path')
        return dict(env, **{PROFILE: str(int(plan['arm'] == 'observed'))})

    def after_execution(outcome, row, plan):
        local_cache.after_execution(outcome, row, dict(plan, arm='stock'))
        outcome.update(arm=plan['arm'], clean_speed=plan['arm'] == 'clean')

    ctx.THIS, ctx.selector = THIS, PROFILE
    ctx.extra_sources = (*ctx.extra_sources, THIS, PARSER, smoke.THIS)
    ctx.baseline, ctx.environment = baseline, environment
    ctx.request_route, ctx.after_execution, ctx.decision = route, after_execution, decision
    ctx.protocol.update(
        order=list(ORDER), dedicated_cache_rows=0, added_cache_array_bytes=0,
        scope='Same binary, ordinary row cache, whole-request reader and frozen requests in both arms. '
              'Enable the PLE clocks in one arm and reverse process order in the second pair.',
        decision='Both first and subsequent prefill/TTFT ratios must stay within 5 percent. Only test '
                 'a split reader if both observed first runs expose at least 0.5 seconds of lease wait '
                 'with unissued reads and at least one second of downstream caller wait.',
        limits='Software queue state at publication is not SSD occupancy. Lease and caller waits '
               'are overlapping observations. They provide no direct speedup or adoption claim.')
    return ctx


if __name__ == '__main__':
    require(sys.executable == bank.basis.reference.model.PYTHON, 'use the pinned controller interpreter')
    if sys.argv[1:2] == ['--build']:
        _, action = sys.argv[1:]
        build_harness()[0].main(action)
    elif sys.argv[1:] == ['--host-fixture']:
        build_harness()[1].host_fixture()
    elif sys.argv[1:2] == ['--smoke']:
        _, case, action = sys.argv[1:]
        require(case in SMOKE_KEYS, 'select the STOP or direct-writer validation')
        native_smoke(case, action)
    else:
        wait.speed.clock.main(experiment())
