"""Check the ranked extra-slot profile, including actual prefill loans."""

import fcntl
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_decode_extra_capacity_replay as replay
import dflash2_decode_small_kv_restore as small
import dflash2_primary_restore as primary
from make_profile import write_profile

bank, basis, require = small.bank, small.basis, small.require
quota = replay.quota
validation = basis.validation
THIS = str(Path(__file__).resolve().relative_to(bank.P))
KEY = 'dflash2_decode_ranked_capacity_restore_v1'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('host', 'stock', 'ranked')
REPLAY_KEY = 'dflash2_decode_extra_capacity_same_budget_replay_v1'
REPLAY_COMMIT = 'b92cf4eeb'
CONTROL_COMMIT = 'c02c2d9b6'
FLOOR = small.reference.FLOOR
PLAN = dict(order=list(ORDER), kv_resident=12288, context=262144,
            scope='Use one retained small-KV executable and the same global loader for both arms. '
                  'Verify stock parity against the per-layer control, then add the 52 ranked residents.',
            gates='Require actual placement at startup. Process the original 16385-token prefix first, '
                  'switch to the 33-token conversation, then restore from RAM and read 118785 fresh '
                  'tokens. Require complete mode-16 prefill, original loan tail and full expert readback.',
            limits='Bounded correctness and memory admission. Ranked placement can change numerical output. '
                   'Whole physical fill, near-context behavior and clean speed are separate gates.')
LOAN = re.compile(r'^strata loan audit: phase=layout chunk=(\d+) first=(\d+) slots=(\d+) '
                  r'bytes=(\d+) need=(\d+) lent=(\d+) mask_match=1$', re.M)


def projections():
    evidence = bank.previous.historic(REPLAY_COMMIT, REPLAY_KEY)
    require(evidence == validation.committed(bank.RESULT, (REPLAY_KEY,)) and evidence['ranked_beats_uniform'],
            'recover the reviewed first-half-ranked layout')
    _, data, windows, membership, formats, observed = replay.replay.inputs()
    require(observed['routing_sha256'] == evidence['routing_sha256'], 'routing capture changed')
    order, stock, sizes, _ = quota.stock_geometry(bank.P / quota.PROFILE, membership, formats)
    train, _ = replay.replay.count_routes(data, [width for _, width in windows])
    ranked = evidence['comparisons'][0]['cases']['ranked']
    extra = replay.additions(order, stock, sizes, train)[:ranked['slots_added']]
    require(quota.rank_sha256(sorted(extra)) == ranked['extra_members_sha256']
            and sum(sizes[layer] for layer, _ in extra) == ranked['bytes_added'],
            'reproduced ranking differs from the held-out result')
    expected = {row['arm']: {k: v for k, v in row.items() if k not in ('training_half', 'arm')}
                for row in evidence['loader_geometry']['cases'] if row['training_half'] == 0}
    profiles = {}
    for arm, additions in (('stock', ()), ('ranked', extra)):
        slots = [*stock[:quota.PROTECTED], *additions, *stock[quota.PROTECTED:]]
        profiles[arm], _ = quota.global_profile(slots, order, sizes)
        require(replay.profile_geometry(order, stock, sizes, additions) == expected[arm],
                'reproduced loader geometry differs')
    return expected, profiles


def check_placement(log, path, geometry):
    slots = geometry['expected_slots']
    lent = geometry['loan_slots']
    expected = (f'strata generate: profile {path}: 24576 ranked pairs, built for 24576 slots',
                f'strata generate: pre-filled {slots} of {slots} slots from the profile; slot 0 verified',
                'PROFILE, ranked by routing frequency, no eviction.')
    require(all(log.count(line) == 1 for line in expected) and 'R4.2g PER-LAYER:' not in log,
            'actual global loader or resident count differs')
    loans = [list(map(int, row)) for row in LOAN.findall(log)]
    need = [row[4] for row in loans]
    phases = re.findall(r'^strata loan audit: phase=(\w+)', log, re.M)
    require(len(loans) == 2 and phases == ['layout', 'lend', 'payload', 'refill'] * 2
            and all(row[:4] == [8192, geometry['loan_first'], slots, geometry['loan_bytes']]
                    and row[-1] == lent for row in loans)
            and all(0 < value <= geometry['loan_bytes'] for value in need), 'actual loan geometry differs')
    payload = (f'strata loan audit: phase=payload rows={slots} bytes={geometry["expected_arena_bytes"]} '
               f'lent={lent} same_slots=1 payload_match=1')
    require(log.splitlines().count(payload) == 2, 'prefill refill did not verify every expert')
    return loans


def experiment():
    peer = basis.core.source.device.load_module('ranked_capacity_restore', primary.restore.__file__)
    paths = {arm: ROOT / f'{arm}.bin' for arm in ORDER[1:]}
    peer.ROOT, peer.KEY, peer.ORDER = ROOT, KEY, ORDER
    peer.workloads = small.reference.restore.workloads

    def environment(row, case):
        env = small.environment(row, dict(case, name='smaller'))
        return dict(env, STRATA_SYCL_CACHE_LOAN_AUDIT='1')

    def inputs(revision):
        _, baseline, timing = small.prerequisites()
        control = validation.committed(bank.RESULT, (small.KEY,))
        require(control == bank.previous.historic(CONTROL_COMMIT, small.KEY)
                and small.timing.wait.retained.closed(control, 'closed')
                and all(control[k] == baseline[k] for k in ('binary', 'native_source_commit', 'native_build_sha256')),
                'require the original per-layer small-KV control')
        original = bank.previous.read(small.ROOT / 'record.json')
        require(basis.compact(original) == control, 'sealed control does not match Git')
        pins = dict(original['sources'])
        for path in (THIS, small.THIS, replay.THIS, quota.THIS,
                     'bench/dflash2_decode_residency_replay.py', 'tools/make_profile.py'):
            pins[path] = bank.sha(bank.P / path)
        require(bank.stage.hashed(dict(small.build.source.blobs(bank.P, revision, pins))) == pins
                and all(bank.sha(bank.P / path) == digest for path, digest in pins.items()),
                'commit the exact controller and inherited inputs')
        fields = ('binary', 'native_source_commit', 'native_build_sha256', 'boot', 'driver',
                  'runtime_manifest', 'model_assets', 'configuration', 'environment_template',
                  'native_validation_probe', 'selected_arm', 'ordinary_control', 'python_selected',
                  'dflash2_assets')
        row = {k: baseline[k] for k in fields}
        layout, profiles = projections()
        row.update(source_commit=revision, sources=pins, plan=PLAN, layout=layout,
                   control_sha256=bank.signature(control), timing_sha256=timing, vocab_size=control['vocab_size'])
        old, = (p for p in original['plans'] if p['name'] == 'smaller')
        launch = dict(row, configuration=dict(row['configuration'], args=baseline['validated_dflash2_args']))
        command = small.command(peer, launch)
        require(command == old['command'] and peer.input_plan(False) == old['requests'],
                'the original live RESTORE command or request changed')
        cases = []
        for arm, path in paths.items():
            args = list(command)
            require(args.count('--expert-cache-per-layer') == 1
                    and args[args.index('--expert-cache') + 1] == '1256', 'expected the per-layer control')
            args.remove('--expert-cache-per-layer')
            args[args.index('--expert-profile') + 1] = str(path)
            args[args.index('--expert-cache') + 1] = str(layout[arm]['expert_cache_argument'])
            case = dict(name=arm, root=str(ROOT / arm), near=False, direct=False, requests=old['requests'],
                        command=args)
            case['environment_sha256'] = bank.signature(environment(row, case))
            cases.append(case)
        row['plans'] = cases
        return row, profiles

    def prepare():
        require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'fresh placement cohort required')
        row, profiles = inputs(validation.git('rev-parse', 'HEAD').decode().strip())
        (ROOT / 'host').mkdir(mode=0o700, parents=True)
        for case in row['plans']:
            for name in ('tmp', 'cache'):
                (Path(case['root']) / name).mkdir(mode=0o700, parents=True)
        for arm, path in paths.items():
            write_profile(path, profiles[arm])
            require(quota.read_profile(path) == profiles[arm], 'generated profile failed readback')
        row.update(stage='prepared', outcomes={}, active=False, ownership_closed=True, complete=False,
                   passed=False, speed_eligible=False, profile_files={arm: bank.sha(path) for arm, path in paths.items()})
        peer.save(row)

    def current(row):
        require(peer.compact(row) == validation.committed(bank.RESULT, (KEY,)), 'commit the preceding stage')
        expected, profiles = inputs(row['source_commit'])
        require(all(row[k] == v for k, v in expected.items())
                and all(bank.sha(path) == row['profile_files'][arm] and quota.read_profile(path) == profiles[arm]
                        for arm, path in paths.items()), 'frozen loader or restore inputs changed')
        return expected

    def inspect(log, row, case, requests, pid):
        arm = case['name']
        layout = row['layout'][arm]
        report = small.reference.inspect(peer, log, pid, 'direct', requests, row)
        loans = check_placement(log, paths[arm], layout)
        require(not re.search(r'^strata serve: KV streaming: .*OVERFLOW', log, re.M),
                'small KV overflow')
        if arm == 'stock':
            old = bank.previous.historic(CONTROL_COMMIT, small.KEY)['outcomes']['smaller']
            require(all(report[k] == old[k] for k in ('restored_tokens', 'snapshot', 'requests',
                                                      'suffix_kv', 'record_window_chunks')),
                    'global stock changed the verified per-layer request or restored state')
        ready, = re.findall(r'^strata serve: (\d+) MiB of VRAM free with everything loaded$', log, re.M)
        return dict(report, actual_expert_slots=layout['expected_slots'], loan_records=loans,
                    ready_vram_mib=int(ready), resident_kv_cells=12288)

    peer.prepare, peer.current, peer.environment, peer.inspect = prepare, current, environment, inspect
    return peer


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', *ORDER),
            'select one committed placement qualification stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        ctx = experiment()
        if action == 'prepare':
            ctx.prepare()
        else:
            if action in ORDER[1:]:
                layout = bank.previous.read(ROOT / 'record.json')['layout'][action]
                ctx.INFO = dict(ctx.INFO, kv_resident='12288', expert_slots=str(layout['expected_slots']),
                                expert_cache_mib=str(layout['expected_arena_bytes'] >> 20),
                                conversation_cache_min_free_mib=str(FLOOR))
            ctx.run(action)
