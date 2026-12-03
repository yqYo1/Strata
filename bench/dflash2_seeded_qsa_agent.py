"""Measure sealed DFlash2 builds on the standard agent suite."""

import fcntl
import json
import math
from pathlib import Path
import re
import statistics
import sys

sys.dont_write_bytecode = True

import dflash2_answer_room_reuse as live_cache
import dflash2_seeded_qsa_pair_continuation as pair
from dflash2_v2_generation import model
import qualify_qsa_k_model as official


bank, basis, require = pair.bank, pair.basis, pair.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_seeded_qsa_agent_v1'
TWO_PASS_KEY = 'dflash2_prefill_two_pass_agent_v1'
DUAL_JIT_KEY = 'dflash2_prefill_dual_jit_agent_v1'
CACHE_KEY = 'dflash2_primary_agent_live_cache_v1'
CACHE_PROOF = '33d3a1a97aebc1c62001b57d3128fba6ac781dcb'
RESULT_REVISION = '622d4252c60a61bbf824698da1ba78337fcfea98'
WORKLOAD = 'dflash2_seeded_qsa_agent_v1'
ORDER, ARMS = pair.ORDER, pair.ARMS
JIT_ORDER = ('dflash2',) * 3
CACHE_OFF, CACHE_LIVE = 'cache-off', 'live-only'
CACHE_ORDER = (CACHE_OFF, CACHE_LIVE, CACHE_LIVE, CACHE_OFF)
PHASES = ('agent', 'prompt/32K')
WORK_FIELDS = ('prompt_tokens', 'reused_tokens', 'read_tokens', 'generated_tokens',
               'drafts_accepted', 'drafts_offered')
PLAN = dict(order=list(ORDER),
    scope='Three independent counterbalanced pairs on the verified seeded JIT and B570 AOT images. '
          'Use the production server and standard bench.sh --long --think --runs 1. Enable live prefix '
          'reuse in both arms and keep all periodic, root, turn and parked checkpoints off.',
    work='Pin the benchmark files, cache seed, placement, actual native executable, and all launch inputs. '
         'Match wire bodies, fresh/reused tokens, generated and drafted tokens, prefill route and experts '
         'when qualifying a timing pair. Keep each session and every measured turn even if trajectories differ.',
    decision='Report all per-turn paired PP, TTFT and TG ratios with separate matched-prefill and matched-decode '
             'flags. Record descriptive follow-up ratios for all pairs. Apply the preservation gate only to '
             'matched work. Require three matched pairs, prefix reuse on each follow-up, '
             'geometric-mean TTFT ratio <=1 and TG ratio >=1. Report nominal 32K independently and '
             'require >=32768 actual fresh tokens for a long-prefill claim.',
    stop='Stop on the first input, runtime, ownership, validation, fault or incomplete suite failure. '
         'No speed-based exclusions or default adoption. The existing long-generation decision stays separate.')
JIT_PLAN = dict(order=list(JIT_ORDER),
    scope='Three independent standard bench.sh --long --think sessions on the repaired two-pass JIT build. '
          'Use its own verified physical context and the exact serving settings from the sealed 96K JIT run. '
          'Enable live prompt reuse and disable periodic, root, turn and parked checkpoints.',
    evidence='Keep each of six turns, actual 32K prompt extent, routes, client TTFT and engine clocks. '
             'Check native request, expert, prefill and DFlash2 tap evidence. Report follow-up prefix reuse, '
             'per-process median TTFT and TG, and per-turn matches of request and executed work. Keep '
             'variable-work sessions as descriptive evidence. Separate nominal 32K from actual fresh extent.',
    stop='Stop on the first input, runtime, ownership, validation, fault or incomplete suite failure. '
         'Record this build as a reference for later comparisons. No inference adoption or speed-based exclusions.')
DUAL_JIT_PLAN = dict(JIT_PLAN,
    scope='Three independent standard bench.sh --long --think sessions on the current dual-image build '
          'with JIT selected. Require its own physical context and recovery receipts. Keep live prefix '
          'reuse and disable periodic, root, turn and parked checkpoints.')
CACHE_PLAN = dict(order=list(CACHE_ORDER), answer_room_proof=CACHE_PROOF,
    scope='Two independent counterbalanced pairs on the retained primary image. Run the same standard thinking-on '
          'agent suite. Change only --prompt-cache and disable periodic, root, turn and parked checkpoints in both arms.',
    evidence='Keep each of six agent turns, the actual nominal 32K request, native token and expert counts, both '
             'phase clocks, client TTFT and the actual prefill and drafter paths. Preserve divergent histories.',
    decision='Require matched wire bodies and prompt extents on all five follow-ups in both pairs. Cache off must '
             'read every prompt token and live-only must reuse a prefix on each follow-up. Require lower summed '
             'follow-up prefill and TTFT in both pairs. Keep decode work matching separate from that decision.',
    limits='Agent throughput is specific to this workload. The nominal 32K request only counts as long when at '
           'least 32768 tokens are read. Repeat the sustained reconciliation task before changing the launch preset.')


def baseline(arm):
    row = pair.baseline(arm)
    decision = bank.previous.historic(RESULT_REVISION, pair.KEY)
    receipt = bank.previous.historic(RESULT_REVISION, pair.experiment(arm).KEY)
    require(decision == basis.validation.committed(bank.RESULT, (pair.KEY,))
            and decision['decision']['decode_preserved'] and not decision['decision']['adopted']
            and receipt['binary'] == row['binary'] and receipt['native_source_commit'] == row['native_source_commit']
            and receipt['native_build_sha256'] == row['native_build_sha256'],
            'require the exact images and successful isolated long-generation gate')
    return dict(row, continuation_decision_sha256=bank.signature(decision))


def command(case):
    root = Path(case['root'])
    return ['/bin/sh', str(bank.P / 'bench.sh'), '--config', str(root / 'config.json'),
            '--port', str(case['port']), '--long', '--think', '--runs', '1',
            '--workload-id', WORKLOAD, '--fail-fast-engine-error', '--ready-timeout', '600',
            '--out', str(root / 'bench')]


def read_suite(root, workload_id):
    path, = (root / 'bench').glob('*/results.json')
    result = bank.previous.read(path)
    params, identity, out = (result[k] for k in ('params', 'comparison_identity', 'results'))
    client = official.d.client
    journal = client.verify_request_journal(path.parent)
    workload = dict(workload_id=workload_id, nonce=workload_id, nonce_policy='fixed-id')
    require(result['complete'] and not out['failures'] and not out['skipped']
            and params['runs'] == 1 and params['long'] and params['think'] and params['started_server']
            and not params['long_generation'] and not params['long_generation_only']
            and identity['context'] == result['machine']['context'] == 262144
            and identity['workload'] == params['workload'] == workload
            and identity['client'] == client.client_fingerprint()
            and journal['valid'] and journal['complete'] and not journal['pending'],
            'require the owned standard suite and its exact journal, client and context')
    events = [json.loads(line) for line in (path.parent / 'requests.jsonl').read_text().splitlines()]
    starts = {event['index']: event for event in events if event['kind'] == 'start'}
    samples = []
    for event in events:
        if event['kind'] != 'result':
            continue
        sample, start = event['sample'], starts[event['request_index']]
        require(sample['ok'] and sample['stream_complete'] and sample['request_sha256'] == start['request_sha256']
                and start['thinking'] is (event['phase'] != 'calibration'), 'request or thinking state differs')
        samples.append(dict(sample, phase=event['phase'], run=event['run'], turn=event['turn']))
    order = ['warm-up/chat', 'calibration', 'calibration', 'warm-up/prompt', *(['chat'] * len(client.PROMPTS)),
             'prompt/4K', 'prompt/16K', *(['agent'] * (client.AGENT_TURNS + 1)), 'prompt/32K']
    require([s['phase'] for s in samples] == order, 'unexpected standard-suite request order')
    turns = [s for s in samples if s['phase'] == 'agent']
    report = out['agent']
    session, = report['sessions']
    nominal, = out['prompts']['32K']['requests']
    fields = (*WORK_FIELDS, 'request_sha256', 'prompt_ms', 'decode_ms', 'ttft_s')
    require(report['complete_sessions'] == 1 and not report['partial_sessions'] and not report['failed_sessions']
            and client.agent_complete(session) and [s['turn'] for s in turns] == list(range(6))
            and all(s['reasoning_chars'] > 0 and all(s[k] == a[k] for k in fields)
                    for s, a in zip(turns, session, strict=True))
            and out['prompts']['32K']['target_tokens'] == 32768
            and all(nominal[k] == samples[-1][k] for k in fields),
            'incomplete or inconsistent agent or nominal 32K evidence')
    for sample in samples:
        if sample['phase'] in PHASES:
            basis.comparison.require_valid_client_ttft(sample)
            require(all(type(sample[k]) is int and sample[k] >= 0 for k in WORK_FIELDS)
                    and sample['read_tokens'] + sample['reused_tokens'] == sample['prompt_tokens']
                    and sample['read_tokens'] > 0 and sample['generated_tokens'] > 0
                    and sample['drafts_accepted'] <= sample['drafts_offered']
                    and sample['prompt_tps_source'] == sample['decode_tps_source'] == 'engine'
                    and all(math.isfinite(sample[k]) and sample[k] > 0 for k in ('prompt_ms', 'decode_ms')),
                    'actual positive prefill/decode clocks and conserved work are required')
    tg = statistics.median(1000 * s['generated_tokens'] / s['decode_ms'] for s in turns[1:])
    return dict(samples=samples, decode_rates=dict(agent_followup=tg), journal=journal)


def route_key(sample):
    return '32K' if sample['phase'] == 'prompt/32K' else f'agent-{sample["turn"]}'


def routes(text, samples, arm, *, route_details=None, ranking=None):
    pair.prior.primary.continuation.standard.profiles.check_profile_startup(text, 'original', path=ranking)
    require(arm == 'dflash2' and text.count('strata native head DPAS: ready=1 columns=4 layout=canonical') == 1
            and not any(marker in text for marker in ('strata trace:', 'strata loan audit:', 'strata decode timing:')),
            'unexpected native head, drafter or observer')
    footer = pair.clock.footer
    headers = list(re.finditer(footer.HEADER, text, re.M))
    copies = list(re.finditer(footer.COPY, text, re.M))
    require(len(headers) == len(copies) == len(samples), 'one native request and expert footer per wire request')
    checked = {}
    for i, (header, copy, sample) in enumerate(zip(headers, copies, samples, strict=True)):
        start = copies[i - 1].end() if i else 0
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        require(header.end() <= copy.start() < end
                and tuple(map(int, header.groups())) == tuple(sample[k] for k in WORK_FIELDS),
                'native and client request work differs')
        if sample['phase'] not in PHASES:
            continue
        frame = text[start:header.start()]
        work = dict(zip(footer.COPY_KEYS, map(int, copy.groups()), strict=True))
        require(all(work[k] == 0 for k in footer.COPY_KEYS[:6])
                and work['cpu_unique_misses'] <= work['cpu_entries'], 'decode placement changed')
        layer_major = frame.count('strata MoE long workspace complete: ')
        early_reads = frame.splitlines().count(pair.PLE.check.CONSUMED)
        require(layer_major <= 1 and early_reads == frame.count(pair.PLE.MARKER) <= 1,
                'ambiguous prefill lifecycle marker')
        prefill = dict(layer_major=bool(layer_major), early_ple_reads=early_reads)
        if layer_major:
            one = pair.prior.primary.speed.workspace.one
            complete = one(frame, 'strata MoE long workspace complete: ')
            require(complete['final_drain'] == 'checked' and complete['decode_changed'] == '0',
                    'dedicated prefill must drain and restore the original decode placement')
            prefill.update(rows=int(complete['rows']),
                           expert_bank=one(frame, 'strata MoE expert bank complete: '),
                           accumulator=one(frame, 'strata MoE accumulator window: '))
        route = dict(prefill=prefill, expert_work=work)
        if route_details is not None:
            route['executed'] = route_details(frame, sample)
        checked[route_key(sample)] = route
    require(len(checked) == 7, 'all six agent turns and the 32K request must reach native closure')
    return checked


def paired_metrics(control, aot):
    turns = {}
    select = lambda process: (s for s in process['evidence']['samples'] if s['phase'] in PHASES)
    for x, y in zip(select(control), select(aot), strict=True):
        key = route_key(x)
        require(key == route_key(y), 'paired request order changed')
        old, new = control['routes'][key], aot['routes'][key]
        same_prefill = (all(x[k] == y[k] for k in (*WORK_FIELDS[:3], 'request_sha256'))
                        and old['prefill'] == new['prefill'])
        same_decode = same_prefill and all(x[k] == y[k] for k in WORK_FIELDS[3:]) and old['expert_work'] == new['expert_work']
        turns[key] = dict(matched_prefill=same_prefill, matched_decode=same_decode,
                          prefill_time_ratio=y['prompt_ms'] / x['prompt_ms'], ttft_ratio=y['ttft_s'] / x['ttft_s'],
                          tg_ratio=(y['generated_tokens'] / y['decode_ms']) / (x['generated_tokens'] / x['decode_ms']),
                          both_reused=x['reused_tokens'] > 0 and y['reused_tokens'] > 0,
                          both_32k_fresh=min(x['read_tokens'], y['read_tokens']) >= 32768)
    follow = [turns[f'agent-{i}'] for i in range(1, 6)]
    return dict(turns=turns,
                followup_exact=all(s['matched_decode'] and s['both_reused'] for s in follow),
                followup_ttft_ratio=statistics.geometric_mean(s['ttft_ratio'] for s in follow),
                followup_tg_ratio=aot['evidence']['decode_rates']['agent_followup'] /
                                  control['evidence']['decode_rates']['agent_followup'])


def decision(rows):
    cases = {arm: iter(rows[arm]['processes']) for arm in ARMS}
    processes = [next(cases[arm]) for arm in ORDER]
    starts = [p['native_identity']['start_ticks'] for p in processes]
    require(all(x < y for x, y in zip(starts, starts[1:])), 'native start order differs')
    pairs = []
    for i in range(0, len(ORDER), 2):
        first, second = processes[i:i+2]
        pairs.append(paired_metrics(first, second) if ORDER[i] == 'control' else paired_metrics(second, first))
    ttft = statistics.geometric_mean(p['followup_ttft_ratio'] for p in pairs)
    tg = statistics.geometric_mean(p['followup_tg_ratio'] for p in pairs)
    return dict(pairs=pairs, followup_ttft_ratio=ttft, followup_tg_ratio=tg,
                followup_preserved=all(p['followup_exact'] for p in pairs) and ttft <= 1 and tg >= 1,
                matched_long_32k=all(p['turns']['32K']['both_32k_fresh'] and p['turns']['32K']['matched_prefill']
                                     for p in pairs), adopted=False)


def configure_agent(ctx, *, cache_control_arm=None):
    base_configuration = ctx.configuration

    def configuration(row, case):
        enabled = case['arm'] != cache_control_arm
        cfg = live_cache.set_live_cache(base_configuration(row, case), enabled=enabled)
        effective = model.server.engine_args(cfg, exe=cfg['exe'], announce=False)
        settings = {'--prompt-cache': str(int(enabled)), '--prompt-cache-every': '0', '--prompt-cache-root': '0',
                    '--turn-token': '-1', '--conversation-cache-mib': '0'}
        for flag, value in settings.items():
            require(effective.count(flag) == 1 and effective[effective.index(flag) + 1] == value,
                    'unexpected effective cache setting: ' + flag)
        return dict(cfg, args=effective)

    ctx.configuration = configuration
    ctx.ROOT, ctx.THIS, ctx.WORKLOAD_ID = bank.B / ctx.KEY.replace('_', '-'), THIS, WORKLOAD
    ctx.command = command
    ctx.evidence_reader.read_complete_suite = read_suite
    ctx.pins = pair.prior.context.pin_reader(ctx.pins, (THIS, live_cache.THIS, *official.DOCS))
    return ctx


def experiment(arm):
    ctx = pair.experiment(arm)
    ctx.KEY = f'{KEY[:-3]}_{arm}_v1'
    ctx.protocol = dict(PLAN, arm=arm, order=list(ctx.ORDER), pair_order=list(ORDER))
    ctx.baseline, ctx.routes = lambda: baseline(arm), routes
    ctx.evidence_reader.decide = lambda processes: dict(closed_sessions=len(processes), adopted=False)
    return configure_agent(ctx)


def jit_decision(processes):
    starts = [p['native_identity']['start_ticks'] for p in processes]
    require(tuple(p['arm'] for p in processes) == JIT_ORDER
            and all(x < y for x, y in zip(starts, starts[1:]))
            and all(p['passed'] and p['complete'] and p['ownership_closed']
                    and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in processes),
            'require three independently closed JIT agent sessions')
    sessions = []
    work_by_request = {}
    for process in processes:
        samples = [s for s in process['evidence']['samples'] if s['phase'] in PHASES]
        initial, *followups, nominal = samples
        require(initial['turn'] == 0 and [s['turn'] for s in followups] == list(range(1, 6))
                and nominal['phase'] == 'prompt/32K', 'agent or nominal long order differs')
        sessions.append(dict(followup_reused_tokens=[s['reused_tokens'] for s in followups],
                             followup_ttft_median_s=statistics.median(s['ttft_s'] for s in followups),
                             followup_tg_median=process['evidence']['decode_rates']['agent_followup'],
                             nominal_32k_fresh_tokens=nominal['read_tokens']))
        for sample in samples:
            key = route_key(sample)
            work = dict(request=sample['request_sha256'], counts=[sample[k] for k in WORK_FIELDS],
                        route=process['routes'][key])
            work_by_request.setdefault(key, []).append(bank.signature(work))
    return dict(sessions=sessions,
                all_followups_reuse=all(all(s['followup_reused_tokens']) for s in sessions),
                matched_work_by_request={key: len(set(values)) == 1 for key, values in work_by_request.items()},
                all_nominal_32k_fresh=all(s['nominal_32k_fresh_tokens'] >= 32768 for s in sessions),
                adopted=False)


def jit_experiment(mode):
    import dflash2_sampled_continuation as sampled
    import dflash2_seeded_qsa_agent_audit as audit

    ctx = sampled.experiment(mode)
    ctx.KEY, ctx.protocol = (DUAL_JIT_KEY, DUAL_JIT_PLAN) if mode == 'dual-jit' else (TWO_PASS_KEY, JIT_PLAN)
    ctx.ORDER = JIT_ORDER

    def agent_routes(log, samples, arm):
        ranking = bank.previous.read(ctx.ROOT / 'record.json')['expert_ranking'] if mode == 'dual-jit' else None
        return routes(log, samples, arm, route_details=audit.signature, ranking=ranking)

    ctx.routes = agent_routes
    ctx.evidence_reader.decide = jit_decision
    ctx.pins = pair.prior.context.pin_reader(ctx.pins, (audit.THIS,))
    return configure_agent(ctx)


def cache_pair(control, live):
    turns = []
    select = lambda process: [sample for sample in process['evidence']['samples'] if sample['phase'] == 'agent']
    for off, on in zip(select(control), select(live), strict=True):
        key = route_key(off)
        require(key == route_key(on) and off['reused_tokens'] == 0, 'unexpected cache-off work or turn order')
        old, new = control['routes'][key], live['routes'][key]
        matched_body = all(off[k] == on[k] for k in ('request_sha256', 'prompt_tokens'))
        matched_decode = (matched_body and old['expert_work'] == new['expert_work'] and all(
            off[k] == on[k] for k in (*WORK_FIELDS[3:], 'output_sha256', 'reasoning_sha256')))
        turns.append(dict(turn=off['turn'], matched_body=matched_body, matched_decode=matched_decode,
                          read_tokens=[off['read_tokens'], on['read_tokens']], reused=on['reused_tokens'],
                          prompt_ms=[off['prompt_ms'], on['prompt_ms']], ttft_s=[off['ttft_s'], on['ttft_s']],
                          tg_ratio=(on['generated_tokens'] / on['decode_ms']) / (off['generated_tokens'] / off['decode_ms'])))
    require([turn['turn'] for turn in turns] == list(range(6)), 'require the standard six agent turns')
    followups = turns[1:]
    prompt_ratio = sum(turn['prompt_ms'][1] for turn in followups) / sum(turn['prompt_ms'][0] for turn in followups)
    ttft_ratio = sum(turn['ttft_s'][1] for turn in followups) / sum(turn['ttft_s'][0] for turn in followups)
    return dict(turns=turns, followup_prompt_ratio=prompt_ratio, followup_ttft_ratio=ttft_ratio,
                followup_matched_decode=all(turn['matched_decode'] for turn in followups),
                eligible=all(turn['matched_body'] and turn['reused'] > 0 for turn in followups)
                    and prompt_ratio < 1 and ttft_ratio < 1)


def cache_decision(processes):
    starts = [p['native_identity']['start_ticks'] for p in processes]
    require(tuple(p['arm'] for p in processes) == CACHE_ORDER
            and all(x < y for x, y in zip(starts, starts[1:]))
            and all(p['passed'] and p['complete'] and p['ownership_closed']
                    and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in processes),
            'require both independent pairs in the committed order')
    pairs = [cache_pair(processes[0], processes[1]), cache_pair(processes[3], processes[2])]
    return dict(pairs=pairs, agent_reuse_gain=all(p['eligible'] for p in pairs), adopted=False)


def cache_experiment():
    import dflash2_primary_continuation as primary
    import dflash2_seeded_qsa_agent_audit as audit

    ctx = primary.experiment()
    before = ctx.baseline

    def qualified_baseline():
        row = before()
        observed = basis.validation.committed(bank.RESULT, (live_cache.KEY,))
        require(observed == bank.previous.historic(CACHE_PROOF, live_cache.KEY)
                and primary.retained.closed(observed, 'closed')
                and observed['decision']['eligible_for_repeated_comparison']
                and all(observed[k] == row[k] for k in ('binary', 'native_source_commit', 'native_build_sha256')),
                'require the successful answer-room screen on this exact engine')
        return dict(row, answer_room_proof_sha256=bank.signature(observed))

    def cache_routes(log, samples, arm):
        require(arm in CACHE_ORDER and (arm != CACHE_OFF or not any(s['reused_tokens'] for s in samples)),
                'unexpected cache selection or cache-off prefix reuse')
        return routes(log, samples, 'dflash2', route_details=audit.signature)

    ctx.KEY, ctx.ORDER, ctx.protocol = CACHE_KEY, CACHE_ORDER, CACHE_PLAN
    ctx.baseline, ctx.routes = qualified_baseline, cache_routes
    ctx.evidence_reader.decide = cache_decision
    ctx.pins = pair.prior.context.pin_reader(ctx.pins, (audit.THIS,))
    return configure_agent(ctx, cache_control_arm=CACHE_OFF)


def main(action, item=None):
    contexts = {arm: experiment(arm) for arm in ARMS}
    require(sys.executable == basis.reference.model.PYTHON, 'use the pinned comparison interpreter')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        if action == 'prepare':
            pair.clock.prepare(contexts[item])
        elif action == 'host':
            basis.comparison.host(contexts[item])
        elif action == 'run':
            index = int(item)
            require(0 <= index < len(ORDER), 'select a planned process')
            rows = pair.prior.checked_progress(contexts, index)
            arm = ORDER[index]
            ctx, row = contexts[arm], rows[arm]
            number = ORDER[:index].count(arm)
            require(rows['control']['seed'] == rows['aot']['seed'], 'require the same NEO cache seed')
            ctx.current(row)
            folder = Path(row['plans'][number]['root']) / 'neo'
            pair.cache.private_copy(Path(row['seed']['path']), folder, tuple(row['seed']['inventory']))
            ctx.run(number)
        else:
            require(action == 'summarize' and item is None, 'select a declared comparison stage')
            rows = pair.prior.checked_progress(contexts, len(ORDER))
            results = basis.validation.committed(bank.RESULT)
            require(KEY not in results and all(pair.prior.retained.closed(r, 'closed') for r in rows.values()),
                    'finish and commit both arms before summarizing')
            results[KEY] = dict(plan=PLAN, evidence={arm: ctx.KEY for arm, ctx in contexts.items()}, decision=decision(rows))
            bank.stage.write(bank.RESULT, results)


if __name__ == '__main__':
    if sys.argv[1:2] in (['two-pass'], ['dual-jit']):
        pair.clock.main(jit_experiment(sys.argv.pop(1)))
    elif sys.argv[1:2] == ['cache-pair']:
        del sys.argv[1]
        pair.clock.main(cache_experiment())
    else:
        main(*sys.argv[1:])
