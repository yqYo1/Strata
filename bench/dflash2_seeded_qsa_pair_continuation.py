"""Compare the isolated QSA prefill image with matched early PLE and DFlash2."""

import fcntl
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True

import dflash2_qsa_prefix_aot_continuation as prior
import dflash2_seeded_qsa_pair_build as build
import prefill_driver_cache as cache

bank, basis, require, clock = prior.bank, prior.basis, prior.require, prior.clock
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_seeded_qsa_pair_continuation_v1'
ORDER, ARMS = prior.ORDER, prior.ARMS
EARLY = build.ordered.reference.early
PLE = prior.ordered.restore.timing
PLAN = dict(prior.PLAN,
            scope='Three counterbalanced process pairs on reproduced seeded JIT and isolated B570 AOT images. '
                  'The same early PLE implementation and private NEO seed are used on both arms.',
            route=prior.PLAN['route'] + ' Require one early PLE consumption for each actual long request in both arms.',
            prior_sustained='69356832fa1f65aa32f9ef3bc32926e5bda73692',
            isolated_speed=build.SPEED_REVISION,
            stop=prior.PLAN['stop'] + ' Require the original bytes of both images and all same-build fixtures.')


def binary_identity(item):
    return item['sha256'], item['bytes']


def baseline(arm):
    reference = prior.retained.baseline()
    record = bank.previous.read(build.root(arm) / 'record.json')
    require(prior.retained.closed(record, 'built'), 'finish the reproduced native build first')
    build.check(arm, record)
    committed_speed = bank.previous.historic(build.SPEED_REVISION, build.SPEED_KEY)
    speed = bank.previous.read(prior.ordered.timing.ROOT / 'record.json')
    require(prior.retained.closed(speed, 'closed')
            and prior.ordered.basis.compact(speed) == committed_speed,
            'recover the sealed launch settings for the original speed comparison')
    runtime_fields = ('boot', 'driver', 'runtime_manifest', 'native_validation_probe',
                      'configuration', 'environment_template', 'model_assets', 'dflash2_assets',
                      'validated_dflash2_args', 'ordinary_control', 'python_contract', 'python_selected', 'selected_arm')
    require(all(speed[k] == reference[k] for k in runtime_fields), 'the measured model or runtime envelope changed')
    if arm == 'control':
        archived, qualified_build = EARLY.archived_build()
        require(binary_identity(archived['binaries']['strata']) == binary_identity(record['binaries']['strata']),
                'the reproduced JIT image differs from its prefill qualification')
        qualified = archived['binaries']
        full_key, restore_key = EARLY.CAPACITY_KEY, EARLY.RESTORE_KEY
        physical, restore = (bank.previous.historic(EARLY.ARCHIVE, key) for key in (full_key, restore_key))
    else:
        qualified = record['binaries']
        qualified_build = record['archive']['sha256']
        physical, restore = (basis.validation.committed(bank.RESULT, (key,))
                             for key in (prior.ordered.PHYSICAL, prior.ordered.RESTORE))
    require(all(prior.retained.closed(row, 'closed') for row in (physical, restore))
            and physical['native_build_sha256'] == restore['native_build_sha256'] == qualified_build
            and physical['outcomes']['full-copy']['final_slot_consumed']
            and restore['physical_sha256'] == bank.signature(physical)
            and restore['outcomes']['early']['early_reads'] == 1
            and all(step['passed'] and step['ownership_closed'] and not step['fresh_faults']
                    for row in (physical, restore) for step in row['outcomes'].values())
            and binary_identity(physical['binary']) == binary_identity(qualified['strata_full_context_diagnostic'])
            == binary_identity(record['binaries']['strata_full_context_diagnostic'])
            and binary_identity(restore['binary']) == binary_identity(record['binaries']['strata'])
            and all(row[k] == reference[k] for row in (physical, restore)
                    for k in ('boot', 'driver', 'runtime_manifest', 'native_validation_probe')),
            'require the original physical context and live RESTORE successes')
    seed = speed['seed']
    require(cache.inventory(Path(seed['path'])) == tuple(seed['inventory']), 'recover the complete original NEO seed')
    return dict(reference, binary=record['binaries']['strata'], native_source_commit=record['native_source_commit'],
                native_build_sha256=bank.signature(build.builder.compact(record)), seed=seed,
                comparison_speed_sha256=bank.signature(committed_speed), physical_context_sha256=bank.signature(physical),
                live_restore_sha256=bank.signature(restore))


def routes(text, samples, drafter):
    checked = prior.primary.routes(text, samples, drafter)
    require(text.count(PLE.MARKER) == len(checked), 'unexpected early PLE read outside a long request')
    start = 0
    for match, sample in zip(re.finditer(prior.primary.footer.HEADER, text, re.M), samples, strict=True):
        frame = text[start:match.start()]
        count = frame.splitlines().count(PLE.check.CONSUMED)
        require(count == frame.count(PLE.MARKER) == int('workload' in sample),
                'both images must consume the early PLE read on every long request')
        if 'workload' in sample:
            checked[sample['workload']]['early_ple_reads'] = count
        start = match.end()
    return checked


def experiment(arm):
    ctx = prior.experiment(arm, ordered_exp=True)
    stem, version = KEY.rsplit('_', 1)
    ctx.KEY = f'{stem}_{arm}_{version}'
    ctx.ROOT, ctx.THIS = bank.B / ctx.KEY.replace('_', '-'), THIS
    ctx.protocol = dict(PLAN, arm=arm, order=list(ctx.ORDER), pair_order=list(ORDER))
    ctx.baseline, ctx.routes = lambda: baseline(arm), routes
    old_environment = ctx.environment

    def environment(row, case):
        env = old_environment(row, case)
        require(env['SYCL_CACHE_PERSISTENT'] == '0' and not any(k.startswith('NEO_CACHE_') for k in env),
                'unexpected inherited persistent cache controls')
        return dict(env, NEO_CACHE_DIR=str(Path(case['root']) / 'neo'), NEO_CACHE_PERSISTENT='1',
                    NEO_CACHE_STATS='0', NEO_CACHE_MAX_SIZE=str(16 << 20))

    ctx.environment = environment
    ctx.pins = prior.context.pin_reader(ctx.pins, (THIS, build.THIS, cache.THIS))
    return ctx


def main(action, item=None):
    contexts = {arm: experiment(arm) for arm in ARMS}
    require(sys.executable == basis.reference.model.PYTHON, 'use the pinned comparison interpreter')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        if action in ('prepare', 'host'):
            ctx = contexts[item]
            if action == 'prepare':
                clock.prepare(ctx)
            else:
                basis.comparison.host(ctx)
        elif action == 'run':
            index = int(item)
            require(0 <= index < len(ORDER), 'select a planned matched run')
            rows = prior.checked_progress(contexts, index)
            arm = ORDER[index]
            row, ctx = rows[arm], contexts[arm]
            number = ORDER[:index].count(arm)
            require(rows['control']['seed'] == rows['aot']['seed'], 'both arms must start from the same NEO seed')
            ctx.current(row)
            folder = Path(row['plans'][number]['root']) / 'neo'
            cache.private_copy(Path(row['seed']['path']), folder, tuple(row['seed']['inventory']))
            ctx.run(number)
        else:
            require(action == 'summarize' and item is None, 'select a declared matched stage')
            rows = prior.checked_progress(contexts, len(ORDER))
            results = basis.validation.committed(bank.RESULT)
            require(KEY not in results and all(prior.retained.closed(r, 'closed') for r in rows.values()),
                    'finish and commit both arms before summarizing')
            results[KEY] = dict(plan=PLAN, candidate=rows['aot']['binary'],
                                evidence={arm: dict(key=contexts[arm].KEY, sha256=bank.signature(contexts[arm].compact(row)))
                                          for arm, row in rows.items()}, decision=prior.decision(rows))
            bank.stage.write(bank.RESULT, results)


if __name__ == '__main__':
    main(*sys.argv[1:])
