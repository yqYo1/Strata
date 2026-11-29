"""Exercise the ranked cache through the last physical context slot."""

import fcntl
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_decode_ranked_capacity_restore as ranked
import dflash2_decode_small_kv_context as control

bank, basis, require = ranked.bank, ranked.basis, ranked.require
validation = basis.validation
THIS = str(Path(__file__).resolve().relative_to(bank.P))
KEY = 'dflash2_decode_ranked_capacity_physical_v1'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = control.ORDER
PLAN = dict(order=['host', *ORDER],
            scope='Run the original standalone token files on the same small-KV build with the '
                  'physically checked ranked cache. Match the live restore profile and scalar KV.',
            gates='Check the exact 1308 loaded slots, short output IDs in range, full 262144-token '
                  'position with zero output, BF16 placement, complete per-layer KV and checked exit.',
            limits='Physical capacity and fallback correctness. Compare clean PP and sustained TG separately.')


def experiment():
    inherited = control.experiment()
    ctx = control.physical.experiment()
    ctx.ROOT, ctx.KEY, ctx.ORDER = ROOT, KEY, ORDER
    raw_evidence = ctx.evidence

    def inputs(revision):
        native, proof = control.qualified()
        original = bank.previous.read(control.ROOT / 'record.json')
        restored = bank.previous.read(ranked.ROOT / 'record.json')
        for cert, name in ((original, control.KEY), (restored, ranked.KEY)):
            require(basis.compact(cert) == validation.committed(bank.RESULT, (name,))
                    and control.timing.wait.retained.closed(cert, 'closed')
                    and cert['native_source_commit'] == native['native_source_commit']
                    and cert['native_build_sha256'] == proof['native_build_sha256'], 'same-build qualification changed')
        require(original['binary'] == native['binaries']['strata_full_context_diagnostic']
                and original['outcomes']['full-copy']['final_slot_consumed']
                and restored['binary'] == native['binaries']['strata']
                and restored['outcomes']['ranked']['actual_expert_slots'] == 1308
                and restored['outcomes']['ranked']['record_window_chunks'] == [0, 0, 15],
                'finish same-build ranked startup and long live restore first')
        layout = restored['layout']['ranked']
        profile = ranked.ROOT / 'ranked.bin'
        require(bank.sha(profile) == restored['profile_files']['ranked']
                and ranked.quota.rank_sha256(ranked.quota.read_profile(profile)) == layout['profile_sha256'],
                'exact checked ranked profile required')
        pins = original['sources'] | restored['sources']
        pins[THIS] = bank.sha(bank.P / THIS)
        require(bank.stage.hashed(dict(control.build.source.blobs(bank.P, revision, pins))) == pins
                and all(bank.sha(bank.P / filename) == h for filename, h in pins.items()),
                'commit exact standalone and inherited files')
        runtime = original['runtime_manifest']
        providers = bank.previous.read(Path(runtime['path']))
        require(bank.sha(runtime['path']) == runtime['sha256'] and len(providers) == runtime['files']
                and all(bank.sha(p) == h for p, h in (providers | original['dflash2_assets']).items()),
                'runtime or draft assets changed')
        basis.comparison.shared.models.model_pins(original['configuration'], original['model_assets'], full=False)
        fields = ('configuration', 'environment_template', 'model_assets', 'native_validation_probe',
                  'boot', 'driver', 'runtime_manifest', 'dflash2_assets', 'draft_arguments', 'vocab_size', 'binary', 'host_binary',
                  'native_source_commit', 'native_build_sha256', 'budgets')
        row = {k: original[k] for k in fields}
        row.update(source_commit=revision, sources=pins, plan=PLAN, selected_layout=layout,
                   profile=dict(path=str(profile), sha256=restored['profile_files']['ranked']),
                   original_sha256=bank.signature(basis.compact(original)),
                   restore_sha256=bank.signature(basis.compact(restored)))
        return row, original

    def cases(row, original):
        plans = []
        for saved in original['cases']:
            root = ROOT / saved['name']
            path = ROOT / Path(saved['fixture']['path']).name
            require(path.read_bytes() == ctx.token_bytes(saved['tokens'])
                    and bank.sha(path) == saved['fixture']['sha256']
                    and bank.signature(inherited.environment(row, saved)) == saved['environment_sha256'],
                    'standalone token fixture or original safety environment changed')
            args = [str(path) if part == saved['fixture']['path'] else part for part in saved['command']]
            require(args.count('--expert-cache-per-layer') == 1
                    and args[args.index('--expert-cache') + 1] == '1256', 'original physical cache changed')
            args.remove('--expert-cache-per-layer')
            args[args.index('--expert-cache') + 1] = str(row['selected_layout']['expert_cache_argument'])
            args[args.index('--expert-profile') + 1] = row['profile']['path']
            case = dict(saved, root=str(root), command=args, fixture=dict(saved['fixture'], path=str(path)))
            case['environment_sha256'] = bank.signature(inherited.environment(row, case))
            plans.append(case)
        require(tuple(case['name'] for case in plans) == ORDER, 'expected the original two physical fixtures')
        return plans

    def evidence(stdout, stderr, row, case, pid):
        result = raw_evidence(stdout, stderr, row, case, pid)
        layout = row['selected_layout']
        slots = layout['expected_slots']
        require(stderr.count(f'pre-filled {slots} of {slots} slots from the profile; slot 0 verified') == 1
                and stderr.count(f'strata generate: profile {row["profile"]["path"]}: 24576 ranked pairs, built for 24576 slots') == 1
                and 'R4.2g PER-LAYER:' not in stderr and len(control.ALLOC.findall(stderr)) == 1
                and not re.search(r'^strata .*KV streaming: .*OVERFLOW', stderr, re.M),
                'actual standalone profile or KV allocation differs')
        return dict(result, resident_kv_cells=12288, expert_slots=slots)

    def prepare():
        require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'fresh physical cohort required')
        row, original = inputs(validation.git('rev-parse', 'HEAD').decode().strip())
        (ROOT / 'host').mkdir(mode=0o700, parents=True)
        for case in original['cases']:
            (ROOT / Path(case['fixture']['path']).name).write_bytes(ctx.token_bytes(case['tokens']))
        row['cases'] = cases(row, original)
        for case in row['cases']:
            for child in ('tmp', 'cache'):
                (Path(case['root']) / child).mkdir(mode=0o700, parents=True)
        ctx.save(dict(row, stage='prepared', outcomes={}, complete=False, passed=False,
                      active=False, ownership_closed=True))

    def current(row):
        expected, original = inputs(row['source_commit'])
        require(basis.compact(row) == validation.committed(bank.RESULT, (KEY,))
                and all(row[k] == v for k, v in expected.items())
                and row['cases'] == cases(row, original), 'frozen ranked physical inputs changed')

    ctx.environment, ctx.evidence, ctx.prepare, ctx.current = inherited.environment, evidence, prepare, current
    return ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', 'host', *ORDER),
            'select one committed physical qualification stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        harness = experiment()
        harness.prepare() if action == 'prepare' else harness.run(action)
