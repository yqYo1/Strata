"""Build and time a fixed routed-expert component from the sealed layer-18 capture."""

import fcntl
import hashlib
import math
from pathlib import Path
import statistics
import subprocess
import sys

sys.dont_write_bytecode = True
import dflash2_decode_query_drafter_build as retained_build
import dflash2_decode_route_snapshot_long as capture
from official_model_sources import merge_delta


bank, require = retained_build.bank, retained_build.require
validation = bank.basis.validation
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_expert_replay_native_v1'
RESULT = 'dflash2_decode_expert_replay_timing_v1'
INTERRUPTED_CLOCK = 'dflash2_decode_expert_replay_clock_bracket_v1'
CLOCK_RESULT = 'dflash2_decode_expert_replay_clock_bracket_v2'
ROOT = bank.B / KEY.replace('_', '-')
TARGET = 'sycl_decode_expert_replay'
SOURCE = 'd55c912b6448671688b09022c195bd27c282a69b'
CAPTURE = '427496254'
FIXTURE = 'bench/sycl/decode_expert_replay.cpp'
CMAKE = 'cmake/sycl_backend.cmake'
CMAKE_SHA256 = 'b2e091fb8589d82527a93fe7270afcf89b0d3c31f43ff3e0b8c45a12c859c12f'
STAGES = ('validate', 'forward', 'reverse', 'forward', 'profile')
PLACEMENTS = ('stock', 'half-budget')
LAYOUT = [18, 18, 20, 17694720000, 2176000, 20460359936, 20785239296, 19987579136]
ROLE_BYTES = (627200, 627200, 921600)
BATCHES, REPLAYS = 4, 32
TIMES = ('total_ms', 'pool_ms', 'cpu_ms', 'tail_ms', 'resident_ms', 'combine_ms', 'gap_ms')
LIMITS = dict(wall=240, cpu=900, rss_cap=4 << 30, text_cap=24 << 20, file_cap=32 << 20, total_cap=64 << 20)
PLAN = dict(order=list(STAGES), placements=list(PLACEMENTS), batches=BATCHES, repetitions=REPLAYS,
            limits=LIMITS, minimum_batch_ms=10, maximum_clock_fraction=0.01, profile_wall_factor=1.10,
            scope='Frozen layer-18 activations, route order and packed weights. Use the production CPU dispatch '
                  'and ordinary resident/combine graphs. Validate both placements against their respective '
                  'all-CPU and all-GPU outputs. Shared expert output is fixed at zero; surrounding layers and '
                  'device activation quantization are outside the timed window.',
            clocks='First replay and union upload are separate. Pool wall includes publication; CPU work is '
                   'the production pool-run subinterval. Tail starts when the pool returns. Profiled device '
                   'envelopes and their intervening gap are separate observations with a clean wall bracket.',
            limits_of_claim='This is a single captured routing window with warmed weights. Both maps keep '
                            'their original membership. Report the local direction without a model speed '
                            'claim or a placement-adoption gate.')
CLOCK_STAGES = ('forward', 'profile', 'reverse', 'profile', 'forward')
CLOCK_PLAN = dict(PLAN, order=list(CLOCK_STAGES),
                  clocks='Bracket each device-clock process with adjacent independent clean processes. '
                         'For each placement, compare its integrated wall median to each of those controls. '
                         'Keep the same 1.10 factor and use device envelopes only from passing brackets.')


def replay_inputs():
    original = bank.previous.historic(CAPTURE, capture.KEY)
    process, = original['processes']
    require(original == validation.committed(bank.RESULT, (capture.KEY,))
            and capture.primary.retained.closed(original, 'closed') and process['passed']
            and process['ownership_closed'] and process['native_exit_code'] == 0 and not process['fresh_faults']
            and original['decision']['placement_replay_admitted'] and original['layer_layout'] == LAYOUT,
            'require the closed same-window placement capture')
    route = process['routes']
    snapshot = route['snapshot']
    parsed, _, ids = capture.short.read_payload(Path(snapshot['path']), snapshot['request'], snapshot['position'])
    require(parsed == snapshot, 'captured activations or expert assignments changed')
    maps = capture.read_maps(original['profiles'])
    masks = tuple(bytes((maps[name][18] >> expert) & 1 for expert in range(capture.short.EXPERTS))
                  for name in PLACEMENTS)
    counts = {name: dict(resident_experts=len({e for e in ids if mask[e]}), resident_rows=sum(mask[e] for e in ids))
              for name, mask in zip(PLACEMENTS, masks, strict=True)}
    require(list(map(sum, masks)) == [26, 26] and counts == route['placements']
            and sum(masks[0][e] and not masks[1][e] for e in ids) == route['rows_to_cpu'] == 7
            and sum(masks[1][e] and not masks[0][e] for e in ids) == route['rows_to_gpu'] == 1,
            'placement capacity or actual routed tier changes differ')
    files = original['snapshot_weights']
    manifest, = (Path(n) for n in files if Path(n).name == 'native_experts.txt')
    shard, = (Path(n) for n in files if n != str(manifest))
    require(bank.sha(manifest) == files[str(manifest)]['sha256'], 'native expert manifest changed')

    def identity(path):
        st = path.stat()
        return dict(realpath=str(path.resolve()), dev=st.st_dev, ino=st.st_ino, bytes=st.st_size,
                    mtime_ns=st.st_mtime_ns, ctime_ns=st.st_ctime_ns)

    require(all(identity(Path(p)) == pin['identity'] for p, pin in files.items()), 'captured weight files changed')
    weights_sha = hashlib.sha256()
    with shard.open('rb', buffering=0) as file:
        for expert in dict.fromkeys(ids):
            for offset, size in zip(LAYOUT[5:], ROLE_BYTES, strict=True):
                start = offset + expert * size
                require(start + size <= files[str(shard)]['identity']['bytes'], 'expert slice exceeds its shard')
                file.seek(start)
                part = file.read(size)
                require(len(part) == size, 'short expert slice')
                weights_sha.update(part)
    require(identity(shard) == files[str(shard)]['identity'], 'weight shard mutated during admission')
    joined = b''.join(masks)
    fields = dict(capture_commit=CAPTURE, snapshot=snapshot, placements=counts, map_sha256=bank.signature(original['profiles']),
                  masks_sha256=hashlib.sha256(joined).hexdigest(), manifest=str(manifest), shard=str(shard),
                  weights_sha256=weights_sha.hexdigest(), weights_bytes=len(set(ids)) * sum(ROLE_BYTES),
                  source_manifest=files, layout=LAYOUT)
    return fields, joined


def build_context():
    load = bank.basis.core.source.device.load_module
    ctx = load('decode_expert_replay_native', bank.P / retained_build.THIS)
    ctx.KEY, ctx.ROOT, ctx.TREE = KEY, ROOT, ROOT / 'source'
    ctx.TARGETS = [*ctx.primary.TARGETS, TARGET]
    ctx.CONTROLLERS = (*ctx.CONTROLLERS, THIS, capture.THIS, capture.short.THIS)
    original_save = ctx.save
    original_check = ctx.check

    def inputs(revision, *, historical=False):
        fields, payload, original = ctx.retained_inputs(revision, historical=historical)
        before = SOURCE + '^'
        patched = merge_delta(payload[CMAKE], CMAKE, before, SOURCE)
        require(bank.stage.hashed({CMAKE: patched})[CMAKE] == CMAKE_SHA256
                and merge_delta(patched, CMAKE, SOURCE, before) == payload[CMAKE],
                'cannot recover the committed replay CMake target')
        raw = validation.git('show', SOURCE + ':' + FIXTURE)
        require(raw == validation.git('show', revision + ':' + FIXTURE)
                and (historical or (bank.P / FIXTURE).read_bytes() == raw), 'the native replay source changed')
        payload.update({CMAKE: patched, FIXTURE: raw})
        replay, _ = replay_inputs()
        fields.update(native_source_commit=SOURCE, overlays=bank.stage.hashed({FIXTURE: raw}),
                      source_files=bank.stage.hashed(payload), replay_inputs=replay, component_plan=PLAN)
        return fields, payload, original

    def save(row):
        if row['stage'] == 'prepared':
            fields, masks = replay_inputs()
            require(row['replay_inputs'] == fields, 'replay inputs changed before build preparation')
            (ROOT / 'masks.bin').write_bytes(masks)
        original_save(row)

    def check(row, committed=True, *, historical=False):
        original = original_check(row, committed, historical=historical)
        if committed:
            require(bank.sha(ROOT / 'masks.bin') == row['replay_inputs']['masks_sha256'], 'regenerated masks differ')
        return original

    ctx.inputs, ctx.save, ctx.check = inputs, save, check
    return ctx


def parse(line):
    return dict(value.split('=', 1) for value in line.split())


def samples(stdout, mode, weights_bytes):
    header, *lines = stdout.strip().splitlines()
    setup = parse(header.removeprefix('setup '))
    require(int(setup['bytes']) == weights_bytes and int(setup['workers']) == 5
            and math.isfinite(float(setup['upload_ms'])) and float(setup['upload_ms']) > 0,
            'invalid placement upload or production pool size')
    if mode == 'validate':
        require(lines == ['verified routes=40 experts=37 placements=2 guards=1 combine=1'], 'parity case incomplete')
        return dict(setup=setup, routes=40, experts=37, checked_placements=2)
    first = [parse(line.removeprefix('first ')) for line in lines[:2]]
    reverse = int(mode == 'reverse')
    require([int(x['arm']) for x in first] == [reverse, 1 - reverse]
            and all(math.isfinite(float(x['total_ms'])) and float(x['total_ms']) > 0 for x in first),
            'invalid first-use timings')
    timer = float(parse(lines[2])['timer_ms'])
    require(math.isfinite(timer) and timer > 0, 'invalid empty clock')
    order = [(batch, arm ^ ((batch % 2) ^ reverse)) for batch in range(BATCHES) for arm in range(2)]
    measured = []
    for (batch, arm), line in zip(order, lines[3:], strict=True):
        row = parse(line)
        require([int(row[k]) for k in ('batch', 'arm', 'repetitions')] == [batch, arm, REPLAYS],
                'timing pair order or duration differs')
        elapsed = {k: float(row[k]) for k in TIMES}
        ready = int(row['ready'])
        require(all(math.isfinite(v) and v >= 0 for v in elapsed.values()) and 0 <= ready <= REPLAYS
                and elapsed['total_ms'] >= max(PLAN['minimum_batch_ms'], 300 * REPLAYS * timer)
                and abs(elapsed['total_ms'] - elapsed['pool_ms'] - elapsed['tail_ms']) < 0.001
                and 0 < elapsed['cpu_ms'] <= elapsed['pool_ms'], 'ineligible host clocks')
        passed_device = 0 < elapsed['resident_ms'] and 0 < elapsed['combine_ms']
        if mode == 'profile':
            require(passed_device and sum(elapsed[k] for k in ('resident_ms', 'combine_ms', 'gap_ms'))
                    <= elapsed['total_ms'] + 0.001, 'device envelopes are incomplete or exceed wall')
        else:
            require(all(elapsed[k] == 0 for k in ('resident_ms', 'combine_ms', 'gap_ms')), 'unexpected device observer')
        measured.append(dict(batch=batch, arm=arm, ready=ready, **elapsed))
    return dict(setup=setup, first=first, timer_ms=timer, samples=measured)


def decision(processes):
    require(len({(p['native_identity']['pid'], p['native_identity']['start_ticks'])
                 for p in processes}) == len(STAGES), 'independent fixture processes required')
    ratios, wall = [], [[], []]
    for p in processes[1:-1]:
        cases = {(r['batch'], r['arm']): r['total_ms'] for r in p['samples']}
        ratios.append([cases[b, 1] / cases[b, 0] for b in range(BATCHES)])
        for arm in range(2):
            wall[arm].extend(cases[b, arm] for b in range(BATCHES))
    profile = processes[-1]['samples']
    overhead = [statistics.median(x['total_ms'] for x in profile if x['arm'] == arm) / statistics.median(wall[arm])
                for arm in range(2)]
    return dict(paired_wall_ratios=ratios, profile_wall_ratios=overhead,
                profile_qualified=all(1 / PLAN['profile_wall_factor'] <= v <= PLAN['profile_wall_factor'] for v in overhead),
                model_speed_qualified=False, adopted=False)


def clock_decision(processes):
    require(tuple(p['mode'] for p in processes) == CLOCK_STAGES and
            len({(p['native_identity']['pid'], p['native_identity']['start_ticks'])
                 for p in processes}) == len(CLOCK_STAGES), 'independent adjacent clock controls required')
    medians = [[statistics.median(r['total_ms'] for r in p['samples'] if r['arm'] == arm) for arm in range(2)]
               for p in processes]
    bounds = []
    factor = PLAN['profile_wall_factor']
    for index in (1, 3):
        ratios = [[medians[index][arm] / medians[ref][arm] for arm in range(2)] for ref in (index - 1, index + 1)]
        bounds.append(dict(profile=index, before=index - 1, after=index + 1, wall_ratios=ratios,
                           eligible=all(1 / factor <= v <= factor for pair in ratios for v in pair)))
    return dict(brackets=bounds, model_speed_qualified=False, adopted=False)


def measurement_sources(row):
    revision = validation.git('rev-parse', 'HEAD').decode().strip()
    build_inputs = row['controller_sources']
    routing_inputs = (capture.quota.THIS, Path(capture.quota.replay.__file__).relative_to(bank.P).as_posix(),
                      'tools/make_profile.py')
    names = set(build_inputs) | set(routing_inputs)
    committed = dict(bank.stage.source.blobs(bank.P, revision, sorted(names)))
    require(committed.keys() == names, 'missing committed replay controller input')
    exact = bank.stage.hashed(committed)
    require(all((bank.P / name).read_bytes() == raw for name, raw in committed.items())
            and all(exact[name] == digest for name, digest in build_inputs.items() if name != THIS),
            'a build or live measurement input changed')
    return revision, exact


def measure(ctx, *, bracket=False):
    row = bank.previous.read(ROOT / 'record.json')
    ctx.check(row, historical=True)
    key, modes, plan = (CLOCK_RESULT, CLOCK_STAGES, CLOCK_PLAN) if bracket else (RESULT, STAGES, PLAN)
    require(key not in validation.committed(bank.RESULT), 'the fixed-work result already exists')
    base = capture.primary.retained.baseline()
    revision, sources = measurement_sources(row)
    data = row['replay_inputs']
    probe = base['native_validation_probe']
    binary = row['binaries'][TARGET]
    identity = bank.signature(ctx.builder.compact(row))
    run_root = ROOT / ('clock-bracket-v2' if bracket else 'measure')
    result = dict(stage='running', source_commit=revision, measurement_source_sha256=bank.signature(sources),
                  native_build_source_commit=row['source_commit'], native_source_commit=row['native_source_commit'],
                  build_sha256=identity, binary=binary, replay_inputs=data,
                  plan=plan, processes=[], complete=False, passed=False, active=False, ownership_closed=True)
    if bracket:
        prior = validation.committed(bank.RESULT, (RESULT,))
        interrupted = validation.committed(bank.RESULT, (INTERRUPTED_CLOCK,))
        require(prior == bank.previous.read(ROOT / 'timing.json') and capture.primary.retained.closed(prior, 'closed')
                and prior['binary'] == binary and prior['build_sha256'] == identity and prior['replay_inputs'] == data
                and not prior['decision']['profile_qualified'] and prior['processes'][0]['checked_placements'] == 2,
                'reverify prior same-image parity and the original unqualified device clocks')
        require(interrupted == bank.previous.read(ROOT / 'clock-bracket.json') and interrupted['stage'] == 'failed'
                and interrupted['ownership_closed'] and len(interrupted['processes']) == 1
                and interrupted['processes'][0]['passed'] and interrupted['build_sha256'] == identity
                and interrupted['binary'] == binary and interrupted['replay_inputs'] == data,
                'preserve the interrupted first bracket and its closed owner')
        result['original_timing_sha256'] = bank.signature(prior)
        result['interrupted_bracket_sha256'] = bank.signature(interrupted)
    try:
        for index, mode in enumerate(modes):
            case = run_root / str(index)
            require(not case.exists() and bank.sha(binary['path']) == binary['sha256']
                    and measurement_sources(row) == (revision, sources)
                    and bank.sha(ROOT / 'masks.bin') == data['masks_sha256']
                    and replay_inputs()[0] == data, 'fixture or frozen inputs changed before execution')
            for subdir in ('tmp', 'cache'):
                (case / subdir).mkdir(mode=0o700, parents=True)
            env = capture.primary.curve.environment(base, dict(root=str(case), index=index))
            env = capture.short.suite.native_environment(base, env)
            env.update(LD_DEBUG='libs', UR_ENABLE_LAYERS='UR_LAYER_PARAMETER_VALIDATION',
                       UR_LOG_VALIDATION=f'level:warning;flush:warning;output:file,{case / "validation.log"}')
            env.pop('UR_LOG_TRACING', None)
            if mode == 'validate':
                env['UR_ENABLE_LAYERS'] = 'UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION'
                env['UR_LOG_TRACING'] = 'level:info;flush:info;output:stderr'
            args = [binary['path'], mode, data['snapshot']['path'], str(ROOT / 'masks.bin'),
                    str(Path(data['manifest']).parent), data['shard'], *map(str, LAYOUT[5:])]
            boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
            cursor, = (line.removeprefix('-- cursor: ') for line in subprocess.check_output(
                ['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'],
                text=True, timeout=15).splitlines() if line.startswith('-- cursor: '))
            owner = ctx.builder.ownership.Owner(case / 'owned', lambda: bank.stage.write(case / 'ownership.json', owner.commands))
            outcome = dict(mode=mode, command=args, environment_sha256=bank.signature(env), host_probe_accepted=False)
            try:
                entry, out, err = owner.run(mode, args, env, bank.P, **LIMITS)
                outcome['native_exit_code'] = entry['exit_code']
                require(ctx.builder.ownership.closed(entry) and entry['exit_code'] == 0,
                        'the fixed-work device fixture failed')
                errors = err.read_text()
                proof = validation.preload_evidence(errors, entry['pid'])
                warning = case / 'validation.log'
                require(proof['loader'] == probe['loader']['path']
                        and (not warning.exists() or warning.stat().st_size == 0)
                        and (mode != 'validate' or 'urEnqueue' in errors), 'device validation is incomplete')
                providers = bank.device.loaded_providers(errors, dict(
                    environment=env, native_validation_probe=probe, runtime_manifest=base['runtime_manifest']))
                leader, = (o for o in entry['owners'] if o['pid'] == entry['pid'])
                outcome.update(samples(out.read_text(), mode, data['weights_bytes']), validation=proof,
                               providers=providers, native_identity=leader, host_probe_accepted=True)
            finally:
                validation.finish(outcome, owner, cursor, boot)
                outcome['passed'] &= outcome.get('driver_after') == row['driver']
                result['processes'].append(outcome)
            require(outcome['passed'], 'device validation or owned teardown failed')
        decide = clock_decision if bracket else decision
        result.update(stage='closed', complete=True, passed=True, decision=decide(result['processes']))
    except BaseException as error:
        result.update(stage='failed', error=repr(error))
        raise
    finally:
        result['ownership_closed'] = all(p['ownership_closed'] for p in result['processes'])
        current = bank.previous.read(bank.RESULT)
        current[key] = result
        bank.stage.write(bank.RESULT, current)
        bank.stage.write(ROOT / ('clock-bracket-v2.json' if bracket else 'timing.json'), result)


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON
            and action in ('prepare', 'configure', 'compile', 'measure', 'clock-bracket'),
            'use the pinned interpreter and one stage')
    ctx = build_context()
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder = ctx.builder
        builder.guards.no_model_owners([])
        builder.ROOT, builder.KEY, builder.TARGETS = ROOT, KEY, ctx.TARGETS
        builder.check, builder.save = ctx.check, ctx.save
        if action == 'prepare':
            ctx.prepare(scope='Bounded fixed-routed expert replay on the qualified stock DFlash2 engine source.',
                        retention='Temporary third image for the fixed-work capture. Keep both phase references '
                                  'and review this image and capture intermediates at comparison closure.')
        elif action in ('measure', 'clock-bracket'):
            measure(ctx, bracket=action == 'clock-bracket')
        else:
            builder.execute(action)
