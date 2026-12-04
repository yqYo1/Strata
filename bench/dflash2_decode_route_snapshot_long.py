"""Capture one matching 96K DFlash2 expert handoff with owned benchmark validation."""

from collections import Counter
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_decode_route_snapshot_check as short
import dflash2_decode_layer_quota_replay as quota
import dflash2_primary_continuation as primary


bank, require = primary.bank, primary.require
validation = primary.basis.validation
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_route_snapshot_long_v2'
ROOT = bank.B / KEY.replace('_', '-')
REFERENCE = '9261c4b44'
PLACEMENT = '308c855dd'
PLACEMENT_KEY = 'dflash2_decode_placement_budget_speed_v1'
WORKLOAD = 'regular-code'
REQUEST, READ, CONTEXT = 5, 96204, 262144
WORK = (*primary.continuation.WORK_FIELDS, 'request_sha256', 'reasoning_sha256', 'output_sha256')
PLAN = dict(primary.PLAN, order=[WORKLOAD],
    scope='Capture the ninth width-four handoff of the original stock 96K thinking code request and its four warm-ups.',
    route='Use the historical wall:5 selector, original expert profile and exact short-qualified native build.',
    evidence='Require matched request bodies, completed production window positions, output and draft work, tier maps '
             f'and input assets. Compare the two pinned maps on the same 40 ordered layer-{short.build.LAYER} routes.',
    limits='Attribution input only. A change in assigned rows admits fixed-work replay, without inferring speed or '
           'physical traffic. No adoption or speed claim.')


def reference_work(process):
    samples = process['evidence']['samples']
    code, = (s for s in samples if s.get('workload') == WORKLOAD)
    require(all('workload' not in s for s in samples[:REQUEST - 1]) and code is samples[REQUEST - 1]
            and code['read_tokens'] == READ, 'unexpected reference warm-ups or long body')
    return [dict((k, s[k]) for k in WORK) for s in (*samples[:REQUEST - 1], code)]


def read_maps(profiles):
    active = {}
    for name, pin in profiles.items():
        path = Path(pin['path'])
        require(bank.sha(path) == pin['sha256'], 'expert profile changed: ' + name)
        ranked = quota.read_profile(path)
        require(len(ranked) == len(set(ranked)) == quota.replay.LAYERS * short.EXPERTS
                and all(0 <= layer < quota.replay.LAYERS and 0 <= expert < short.EXPERTS for layer, expert in ranked)
                and bank.sha(path) == pin['sha256'], 'profile does not cover every expert exactly once')
        active[name] = quota.masks(ranked[:quota.EXPECTED_SLOTS])
    return active


def baseline():
    build = short.build.context()
    native = bank.previous.read(short.build.ROOT / 'record.json')
    build.check(native, historical=True)
    base = primary.retained.baseline()
    require(native['base_binary'] == base['binary'] and native['base_build_sha256'] == base['native_build_sha256'],
            'the capture does not derive from the original speed image')
    proof = validation.committed(bank.RESULT, (short.KEY,))
    identity = bank.signature(build.builder.compact(native))
    require(proof == bank.previous.read(short.ROOT / 'record.json')
            and primary.retained.closed(proof, 'closed') and proof['build_sha256'] == identity
            and all(c['binary'] == native['binaries']['strata'] for c in proof['cases'])
            and all(p['passed'] and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in proof['outcomes'].values()),
            'require the matched short capture on this image')
    fixture = proof['outcomes']['snapshot']['snapshot']
    parsed, _, _ = short.read_payload(Path(fixture['path']), fixture['request'], fixture['position'])
    require(parsed == fixture, 'the short replay reader no longer matches its qualified fixture')

    original = bank.previous.historic(REFERENCE, primary.KEY)
    evidence = original['processes']
    work = reference_work(evidence[0])
    require(primary.retained.closed(original, 'closed') and all(original[k] == base[k] for k in (
                'binary', 'native_source_commit', 'native_build_sha256'))
            and all(reference_work(p) == work and p['passed'] for p in evidence), 'the retained code reference differs')
    profile_run = bank.previous.historic(PLACEMENT, PLACEMENT_KEY)
    profiles = profile_run['qualified_profiles']
    require(primary.retained.closed(profile_run, 'closed') and set(profiles) == {'stock', 'half-budget'}
            and profile_run['archived_requests'][WORKLOAD] == {k: work[-1][k] for k in ('read_tokens', 'request_sha256')},
            'the profile comparison used a different code body')
    maps = read_maps(profiles)
    args = base['validated_dflash2_args']
    profile = Path(args[args.index('--expert-profile') + 1])
    require('--expert-cache-per-layer' in args
            and quota.replay.expected_membership(profile, quota.EXPECTED_SLOTS) == maps['stock'],
            'the resident map does not describe the original decode placement')

    manifest = Path(args[args.index('--pack') + 1]) / 'native_experts.txt'
    layer = short.build.LAYER
    spec, = (line.split() for line in manifest.read_text().splitlines() if line.startswith(f'{layer} '))
    require(len(spec) == 8 and bank.sha(manifest) == base['model_assets'][str(manifest)]['sha256']
            and (maps['stock'][layer] ^ maps['half-budget'][layer]).bit_count() == 34,
            'the selected layer must use the checked default expert shard')
    shard = args[args.index('--native') + 1]
    weights = {p: base['model_assets'][p] for p in (str(manifest), shard)}
    return dict(base, binary=native['binaries']['strata'], native_source_commit=native['native_source_commit'],
                native_build_sha256=identity, profiles=profiles, short_capture_sha256=bank.signature(proof),
                snapshot_weights=weights, layer_layout=list(map(int, spec)),
                stock_work=work, stock_expert_work=evidence[0]['routes'][WORKLOAD]['expert_work'])


def routes(text, samples, arm):
    row = bank.previous.read(ROOT / 'record.json')
    route = primary.routes(re.sub(r'(?m)^strata trace:[^\n]*\n', '', text), samples, 'dflash2', workloads=(arm,))[arm]
    require(len(samples) == REQUEST and samples[-1]['workload'] == arm == WORKLOAD
            and [dict((k, s[k]) for k in WORK) for s in samples] == row['stock_work']
            and route['expert_work'] == row['stock_expert_work'], 'native request or expert work differs from the stock reference')
    headers = list(re.finditer(primary.footer.HEADER, text, re.M))
    start, stop = headers[-2].end(), headers[-1].start()
    prefix = 'strata decode sample:'
    require(prefix not in text[:start] + text[stop:] and 'strata decode segment clocks: invalid' not in text,
            'the wall observer escaped its selected request')
    frame = text[start:stop]
    samples_by_pos = short.envelope.checked_window_walls(frame.splitlines(), REQUEST, False, short.WIDTH)
    windows = [tuple(map(int, pair)) for pair in re.findall(r'^strata trace: window (\d+) (\d+)$', frame, re.M)]
    require(windows and windows[0] == (READ - 1, 1)
            and all(1 <= width <= short.WIDTH and 0 <= pos <= CONTEXT - width for pos, width in windows)
            and all(1 <= b - a <= width for (a, width), (b, _) in zip(windows, windows[1:]))
            and sum(width - 1 for _, width in windows) == samples[-1]['drafts_offered']
            and list(samples_by_pos) == [pos for pos, width in windows if width == short.WIDTH][8:12],
            'the capture position does not belong to the completed ninth width-four replay')
    path = ROOT / '0' / short.PAYLOAD
    snapshot, _, ids = short.read_payload(path, REQUEST, next(iter(samples_by_pos)))
    counts = Counter(ids)
    layer = snapshot['layer']
    by_profile = {name: {expert for expert in counts if mask[layer] >> expert & 1}
                  for name, mask in read_maps(row['profiles']).items()}
    to_cpu = by_profile['stock'] - by_profile['half-budget']
    to_gpu = by_profile['half-budget'] - by_profile['stock']
    moves = to_cpu | to_gpu
    return dict(snapshot=snapshot, positions=list(samples_by_pos),
                placements={name: dict(resident_experts=len(entries), resident_rows=sum(counts[e] for e in entries))
                            for name, entries in by_profile.items()},
                changed_experts=len(moves), changed_rows=sum(counts[e] for e in moves),
                rows_to_cpu=sum(counts[e] for e in to_cpu), rows_to_gpu=sum(counts[e] for e in to_gpu))


def decision(processes):
    process, = processes
    require(process['passed'] and process['ownership_closed'] and process['native_exit_code'] == 0
            and not process['fresh_faults'], 'the guarded capture must finish normally')
    return dict(capture_qualified=True, placement_replay_admitted=process['routes']['changed_rows'] > 0,
                sustained_speed_qualified=False, adopted=False)


def experiment():
    ctx = primary.experiment()
    original_pins, original_environment = ctx.pins, ctx.environment
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, (WORKLOAD,)
    ctx.baseline, ctx.protocol, ctx.routes = baseline, PLAN, routes
    ctx.command = lambda plan: [*primary.continuation.command(plan), '--long-generation-workload', WORKLOAD]
    ctx.evidence_reader.read_complete_suite = lambda root, workload_id: primary.continuation.read_complete_suite(
        root, workload_id, workloads=(WORKLOAD,))
    ctx.evidence_reader.decide = decision

    def environment(row, plan):
        value = original_environment(row, plan)
        require(value.get('STRATA_SYCL_VERIFY_NATIVE_CAPTURE') == '0'
                and not any(k in value for k in (short.FLAG, short.SELECTOR, 'STRATA_TRACE')),
                'unexpected graph or parent observer')
        return dict(value, STRATA_TRACE='1', **{short.FLAG: str(Path(plan['root']) / short.PAYLOAD), short.SELECTOR: 'wall:5'})

    def pins(revision):
        sources = original_pins(revision)
        for name in (THIS, short.THIS, short.build.THIS, quota.THIS, 'tools/make_profile.py', 'tools/sycl/cpu_work_census.py',
                     'bench/sycl/decode_segment_clocks.py', 'bench/sycl/decode_segment_envelopes.py'):
            path = bank.P / name
            require(path.read_bytes() == validation.git('show', f'{revision}:{name}'), 'commit the exact capture reader: ' + name)
            sources[name] = bank.sha(path)
        return sources

    ctx.pins, ctx.environment = pins, environment
    return ctx


if __name__ == '__main__':
    primary.clock.main(experiment())
