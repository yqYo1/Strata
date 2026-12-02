"""Compare sustained DFlash2 decode on the primary and QSA AOT images."""

import fcntl
from pathlib import Path
import statistics
import sys

import dflash2_primary_continuation as primary
import dflash2_prefill_owned_kv_stage_context as two_pass_context
import dflash2_prefill_two_pass_aot_speed as two_pass_timing
import dflash2_qsa_prefix_aot_context as context
import dflash2_seeded_qsa_127k_qualification as ordered


bank, basis, require = primary.bank, primary.basis, primary.require
clock, retained, qualified = primary.clock, primary.retained, context.qualified
KEY = 'dflash2_qsa_prefix_aot_continuation_v1'
ORDERED_KEY = 'dflash2_seeded_qsa_127k_continuation_v2'
TWO_PASS_KEY = 'dflash2_prefill_two_pass_aot_continuation_v1'
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORDER = qualified.timing.ORDER
ARMS = ('control', 'aot')
IDENTITY = ('binary', 'native_source_commit', 'native_build_sha256')
PREFILL_WORK = ('residual_gpu_rows', 'direct_pieces', 'kv', 'bank_h2d_requested_bytes', 'placement_preserved')
DECODE_WORK = ('generated_tokens', 'drafts_accepted', 'drafts_offered')
PLAN = dict(primary.PLAN, order=list(ORDER),
    scope='Run three counterbalanced process pairs on the exact primary and B570-prefix AOT images. '
          'Use the same fixed thinking-enabled split-v1 code and prose bodies and mode16 handoff. '
          'Only the admitted backend image changes. Keep both independent request clocks.',
    decision='Record every PP-time, TTFT and TG ratio by workload. Decode preservation requires equal '
             'fresh prefill work, equal decode work counts and geometric-mean AOT/control TG >= 1 for each '
             'workload. Track observed draft classes independently. Different generation work may still '
             'describe workload throughput. Agent sessions and any missing draft class need separate evidence.',
    stop='Stop on source, workload, route, ownership, validation or fault failure. Keep all closed samples.')
ORDERED_PLAN = dict(PLAN,
    scope='Run three counterbalanced process pairs on the retained primary and the exact 126977-token '
          'ordered-exp AOT image. Use the same thinking-enabled 96K code and prose bodies. Both processes '
          'receive the early-PLE switch. It takes effect on the AOT image only. Keep decode settings fixed.',
    route=PLAN['route'] + ' Require the actual early PLE consumption on the two AOT long prompts.',
    prior_attempt='f37169c1c',
    admission='Recover historical build controllers from their pinned Git revisions. Check live measured '
              'build inputs and executable identities and the separately pinned current measurement sources.')
TWO_PASS_PLAN = dict(PLAN,
    scope='Run the fixed thinking-enabled 96K code and prose workloads on the repaired JIT image '
          'and the B570 AOT image measured at 253,919 input tokens. Use the primary 96K mode16 '
          'route with Attention input copies, DFlash2 and four standard warmups in both arms.',
    admission='Require the exact full-slot, RAM RESTORE and STOP campaign on the candidate. '
              'Check both build identities and their shared runtime before decoding.')


def two_pass_baseline(arm):
    correctness = basis.validation.committed(bank.RESULT, (two_pass_context.AOT_KEY,))
    require(retained.closed(correctness, 'closed')
            and tuple(correctness['outcomes']) == two_pass_context.ORDER
            and all(case['passed'] and case['ownership_closed'] and case['native_exit_code'] == 0
                    and not case['fresh_faults'] for case in correctness['outcomes'].values()),
            'complete the AOT full-context, RESTORE and STOP campaign before continuation')
    native, donor, identity = two_pass_context.experiment(aot=True).runtime()
    speed = basis.validation.committed(bank.RESULT, (two_pass_timing.KEY,))
    image = speed['arms']['aot']
    jit = basis.validation.committed(bank.RESULT, (two_pass_context.KEY,))
    require(image == dict(binary=native['binaries']['strata'], native_source_commit=native['native_source_commit'],
                          native_build_sha256=identity)
            and speed['arms']['control'] == dict(binary=jit['binary'], native_source_commit=jit['native_source_commit'],
                                                 native_build_sha256=jit['build_sha256'])
            and correctness['binary'] == image['binary'] and correctness['build_sha256'] == identity
            and correctness['diagnostic'] == native['binaries']['strata_full_context_diagnostic']
            and correctness['aot_speed_sha256'] == donor['aot_speed_sha256'] == bank.signature(speed)
            and correctness['jit_context_sha256'] == donor['jit_context_sha256'] == bank.signature(jit),
            'the context campaign must qualify the measured candidate')

    local = bank.previous.read(two_pass_timing.ROOT / 'record.json')
    require(two_pass_timing.basis.compact(local) == speed
            and all(p['kv_arm'] == 'retain' for p in local['plans']),
            'reuse the measured serving inputs, model assets and KV retention')
    fields = ('configuration', 'environment_template', 'ordinary_control', 'model_assets', 'dflash2_assets',
              'validated_dflash2_args', 'python_contract', 'python_selected', 'boot', 'driver',
              'runtime_manifest', 'native_validation_probe', 'template')
    result = {key: local[key] for key in fields}
    return dict(result | speed['arms'][arm], selected_arm='retain',
                comparison_speed_sha256=bank.signature(speed), two_pass_context_sha256=bank.signature(correctness))


def baseline(arm):
    row = retained.baseline()
    speed = basis.validation.committed(bank.RESULT, (qualified.timing.KEY,))
    require(retained.closed(speed, 'closed') and speed['decision']['candidate_eligible']
            and speed['arms']['control'] == {key: row[key] for key in IDENTITY},
            'require the exact primary image from the counterbalanced prefill comparison')
    image = speed['arms'][arm]
    full_key, live_key = context.physical.KEY, context.restore.KEY
    if arm == 'aot':
        native, probe = qualified.admitted_build()
        require(probe == row['native_validation_probe'] and image['binary'] == native['binaries']['strata'],
                'the continuation candidate differs from the measured AOT image')
        full_key, live_key = context.CORRECTNESS_KEY, context.RESTORE_KEY
    physical = basis.validation.committed(bank.RESULT, (full_key,))
    live = basis.validation.committed(bank.RESULT, (live_key,))
    require(retained.closed(physical, 'closed') and retained.closed(live, 'closed')
            and physical['outcomes']['full-copy']['final_slot_consumed']
            and physical['native_build_sha256'] == image['native_build_sha256']
            and live['physical_context_sha256'] == bank.signature(physical)
            and live['model_assets_sha256'] == speed['model_assets_sha256']
            and live['drafter_assets'] == row['dflash2_assets']
            and all(live[key] == value for key, value in image.items())
            and all(live[key] == row[key] for key in ('boot', 'driver', 'runtime_manifest', 'native_validation_probe'))
            and tuple(live['outcomes']) == context.restore.ORDER,
            'require completed physical-context and live RESTORE checks on the serving image')
    for label, parked in (('short-copy', 32769), ('near-copy', 253919)):
        case = live['outcomes'][label]
        require(case['complete'] and case['passed'] and case['ownership_closed']
                and case['native_exit_code'] == 0 and not case['fresh_faults']
                and case['restored_tokens'] == parked and case['requests'][-1]['prompt'] == parked + 8209,
                'the serving image must pass both real RAM restore and suffix cases')
    return dict(row, **image, comparison_speed_sha256=bank.signature(speed),
                physical_context_sha256=bank.signature(physical), live_restore_sha256=bank.signature(live))


def retained_ordered_build():
    build = ordered.build
    speed = bank.previous.historic(ordered.SPEED_COMMIT, ordered.timing.KEY)
    row = bank.previous.read(ordered.timing.ROOT / 'record.json')
    require(retained.closed(row, 'closed') and ordered.basis.compact(row) == speed
            == basis.validation.committed(bank.RESULT, (ordered.timing.KEY,))
            and row['decision'] == ordered.timing.decision(row['processes'])
            and row['decision']['request_advance'] and not row['decision']['adopted'],
            'require the exact closed 127K performance decision')

    provenance = {}
    for arm, recipe in (('control', build.reference), ('aot', build)):
        record = bank.previous.read(recipe.ROOT / 'record.json')
        compact = build.builder.compact(record)
        image = speed['arms'][arm]
        require(retained.closed(record, 'built') and compact == basis.validation.committed(bank.RESULT, (recipe.KEY,))
                and image['native_build_sha256'] == bank.signature(compact)
                and image['native_source_commit'] == record['native_source_commit']
                and image['binary'] == record['binaries']['strata']
                and all(p['binary'] == image['binary'] and p['native_source_commit'] == image['native_source_commit']
                        for p in row['processes'] if p['arm'] == arm), 'the measured build provenance differs')
        files = record['controller_sources']
        recovered = dict(build.source.blobs(bank.P, record['source_commit'], files))
        require(bank.stage.hashed(recovered) == files, 'unrecoverable historical build controllers')
        provenance[arm] = record

    native, jit = provenance['aot'], provenance['control']
    jit_source = dict(build.source.blobs(bank.P, jit['native_source_commit'], jit['source_files']))
    require(bank.stage.hashed(jit_source) == jit['source_files']
            and bank.stage.hashed(build.projected(jit, native['source_commit'])) == native['source_files'],
            'unrecoverable native source or ordered-exp overlay')
    primary_build = bank.previous.read(retained.PRIMARY.ROOT / 'record.json')
    actual = native['actual_inputs']
    require(native['base_build_sha256'] == speed['arms']['control']['native_build_sha256']
            and native['base_binary'] == jit['binaries']['strata']
            and all(native[key] == jit[key] == primary_build[key]
                    for key in ('foundation', 'external_inputs', 'build_tools', 'driver'))
            and not actual['partial_archive_reuse'] and actual['uncovered'] == 0
            and {p.relative_to(build.TREE).as_posix() for p in build.TREE.rglob('*') if p.is_file()}
                == native['source_files'].keys()
            and all(bank.sha(build.TREE / path) == digest for path, digest in native['source_files'].items())
            and all(bank.sha(path) == digest for path, digest in native['configured_files'].items())
            and all(bank.sha(path) == digest for group in bank.previous.ACTUAL for path, digest in actual[group].items())
            and all(Path(x['path']).stat().st_size == x['bytes'] and bank.sha(x['path']) == x['sha256']
                    for x in native['binaries'].values()), 'the live ordered-exp build differs from its sealed provenance')
    build.check_compiles()
    return native, row


def ordered_baseline(arm):
    reference = retained.baseline()
    physical = basis.validation.committed(bank.RESULT, (ordered.PHYSICAL,))
    restore = basis.validation.committed(bank.RESULT, (ordered.RESTORE,))
    require(retained.closed(physical, 'closed') and retained.closed(restore, 'closed'),
            'complete the physical and live RESTORE checks on the measured ordered-exp build')
    native, speed = retained_ordered_build()
    candidate = speed['arms']['aot']
    common = ('configuration', 'environment_template', 'ordinary_control', 'model_assets', 'dflash2_assets',
              'validated_dflash2_args', 'python_contract', 'python_selected', 'boot', 'driver',
              'runtime_manifest', 'native_validation_probe', 'selected_arm')
    require(all(speed[key] == reference[key] for key in common)
            and physical['native_build_sha256'] == candidate['native_build_sha256']
            and physical['binary'] == native['binaries']['strata_full_context_diagnostic']
            and physical['outcomes']['full-copy']['final_slot_consumed']
            and all(restore[key] == value for key, value in candidate.items())
            and restore['physical_sha256'] == bank.signature(physical)
            and tuple(restore['outcomes']) == ordered.restore.ORDER
            and all(step['passed'] and step['ownership_closed'] and not step['fresh_faults']
                    for step in restore['outcomes'].values())
            and restore['outcomes']['stock']['restored_tokens'] == restore['outcomes']['early']['restored_tokens']
                == ordered.restore.PREFIX
            and restore['outcomes']['stock']['early_reads'] == 0
            and restore['outcomes']['early']['early_reads'] == 1,
            'the retained comparison settings or same-build context/restore evidence differs')
    paired = dict(reference, comparison_speed_sha256=bank.signature(ordered.basis.compact(speed)))
    if arm == 'control':
        return paired
    return dict(paired, **candidate,
                physical_context_sha256=bank.signature(physical), live_restore_sha256=bank.signature(restore))


def selection(ordered_exp, two_pass):
    if two_pass:
        require(not ordered_exp, 'choose one AOT continuation campaign')
        return TWO_PASS_KEY, TWO_PASS_PLAN, two_pass_baseline
    if ordered_exp:
        return ORDERED_KEY, ORDERED_PLAN, ordered_baseline
    return KEY, PLAN, baseline


def experiment(arm, *, ordered_exp=False, two_pass=False):
    ctx = primary.experiment()
    campaign, plan, baseline_for_arm = selection(ordered_exp, two_pass)
    prefix, version = campaign.rsplit('_', 1)
    ctx.KEY = f'{prefix}_{arm}_{version}'
    ctx.ROOT = bank.B / ctx.KEY.replace('_', '-')
    ctx.THIS = THIS
    ctx.protocol = dict(plan, order=list(ctx.ORDER), pair_order=list(ORDER), arm=arm)
    ctx.baseline = lambda: baseline_for_arm(arm)
    controllers = (THIS, context.THIS, context.restore.THIS, context.physical.THIS, *qualified.CONTROLLERS)
    if two_pass:
        controllers += (two_pass_context.THIS, two_pass_timing.THIS, two_pass_timing.build.THIS)
    if ordered_exp:
        controllers += (*ordered.CHECK_INPUTS, ordered.restore.THIS, ordered.capacity.THIS)
        base_environment, check_routes = ctx.environment, ctx.routes
        selector = ordered.restore.timing.check.SELECTOR
        consumed = ordered.restore.timing.check.CONSUMED

        def environment(row, case):
            return dict(base_environment(row, case), **{selector: '1'})

        def routes(text, samples, drafter):
            checked = check_routes(text, samples, drafter)
            count = text.splitlines().count(consumed)
            require(count == text.count(ordered.restore.timing.MARKER)
                    == (len(checked) if arm == 'aot' else 0), 'actual early PLE route differs from the plan')
            return checked

        ctx.environment, ctx.routes = environment, routes
    ctx.pins = context.pin_reader(ctx.pins, controllers)
    return ctx


def checked_progress(contexts, count):
    rows = {}
    for arm, ctx in contexts.items():
        row = bank.previous.read(ctx.ROOT / 'record.json')
        require(ctx.compact(row) == basis.validation.committed(bank.RESULT, (ctx.KEY,))
                and row['plan'] == ctx.protocol and row['host_passed']
                and row['stage'] in ('ready', 'running', 'closed') and row['ownership_closed'] and not row['active']
                and len(row['processes']) == ORDER[:count].count(arm)
                and all(process['passed'] and process['complete'] and process['ownership_closed']
                        and process['native_exit_code'] == 0 and not process['fresh_faults']
                        for process in row['processes']), 'complete and commit the preceding paired stages in order')
        rows[arm] = row
    left, right = (rows[arm] for arm in ARMS)
    shared = ('configuration', 'environment_template', 'ordinary_control', 'model_assets', 'dflash2_assets',
              'validated_dflash2_args', 'python_contract', 'python_selected', 'boot', 'driver',
              'runtime_manifest', 'native_validation_probe', 'selected_arm', 'comparison_speed_sha256', 'sources',
              'budgets')
    require(all(left[key] == right[key] for key in shared) and left['binary'] != right['binary'],
            'the two arms must use the same committed inputs and differ in image')
    control, aot = (contexts[arm] for arm in ARMS)
    for a, b in zip(left['plans'], right['plans'], strict=True):
        control_config = dict(control.configuration(left, a), log='<process>')
        aot_config = dict(aot.configuration(right, b), log='<process>')
        control_env = {k: v.replace(a['root'], '<process>') for k, v in control.environment(left, a).items()}
        aot_env = {k: v.replace(b['root'], '<process>') for k, v in aot.environment(right, b).items()}
        require(control_config == aot_config and control_env == aot_env,
                'the paired launch may differ only by image and private process paths')
    return rows


def paired_workloads(processes):
    starts = [p['native_identity']['start_ticks'] for p in processes]
    require(all(a < b for a, b in zip(starts, starts[1:])), 'independent native starts must match the paired order')
    summaries = {}
    for name in primary.WORKLOADS:
        pairs = []
        for i in range(0, len(ORDER), 2):
            a, b = processes[i:i + 2]
            control, aot = (a, b) if ORDER[i] == 'control' else (b, a)
            x, y = [next(s for s in p['evidence']['samples'] if s.get('workload') == name) for p in (control, aot)]
            old, new = (p['routes'][name] for p in (control, aot))
            pairs.append(dict(prefill_time_ratio=y['prompt_ms'] / x['prompt_ms'],
                              client_ttft_ratio=y['ttft_s'] / x['ttft_s'],
                              decode_rate_ratio=aot['evidence']['decode_rates'][name] / control['evidence']['decode_rates'][name],
                              matched_prefill=all(x[k] == y[k] for k in ('request_sha256', 'read_tokens'))
                                  and all(old[k] == new[k] for k in PREFILL_WORK),
                              matched_decode=all(x[k] == y[k] for k in DECODE_WORK)
                                  and old['expert_work'] == new['expert_work']))
        geomean = statistics.geometric_mean(p['decode_rate_ratio'] for p in pairs)
        summaries[name] = dict(pairs=pairs, decode_rate_geomean=geomean,
                               decode_preserved=geomean >= 1 and all(p['matched_prefill'] and p['matched_decode'] for p in pairs))
    return summaries


def decision(rows):
    positions = dict.fromkeys(ARMS, 0)
    processes = []
    for arm in ORDER:
        processes.append(rows[arm]['processes'][positions[arm]])
        positions[arm] += 1
    summaries = paired_workloads(processes)
    return dict(workloads=summaries, decode_preserved=all(s['decode_preserved'] for s in summaries.values()),
                draft_classes={arm: row['decision']['observed_draft_classes'] for arm, row in rows.items()},
                candidate_sustained_70=rows['aot']['decision']['sustained_70_all_samples'], adopted=False)


def main(action, item=None, *, ordered_exp=False, two_pass=False):
    contexts = {arm: experiment(arm, ordered_exp=ordered_exp, two_pass=two_pass) for arm in ARMS}
    campaign, plan, _ = selection(ordered_exp, two_pass)
    require(sys.executable == basis.reference.model.PYTHON, 'use the pinned interpreter')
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
            require(0 <= index < len(ORDER), 'select a valid pair position')
            arm = ORDER[index]
            checked_progress(contexts, index)
            contexts[arm].run(ORDER[:index].count(arm))
        else:
            require(action == 'summarize' and item is None, 'select a planned continuation stage')
            rows = checked_progress(contexts, len(ORDER))
            results = basis.validation.committed(bank.RESULT)
            require(campaign not in results and all(retained.closed(r, 'closed') for r in rows.values()),
                    'summarize only after the complete, committed paired comparison')
            results[campaign] = dict(plan=plan, candidate=rows['aot']['binary'],
                                     evidence={arm: dict(key=contexts[arm].KEY, sha256=bank.signature(contexts[arm].compact(row)))
                                               for arm, row in rows.items()}, decision=decision(rows))
            bank.stage.write(bank.RESULT, results)


if __name__ == '__main__':
    arguments = sys.argv[1:]
    mode = arguments.pop(0) if arguments and arguments[0] in ('ordered-exp', 'two-pass') else None
    main(*arguments, ordered_exp=mode == 'ordered-exp', two_pass=mode == 'two-pass')
