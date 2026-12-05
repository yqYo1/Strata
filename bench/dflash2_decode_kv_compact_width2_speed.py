"""Compare adding width-two compact KV on the original 33K thinking request."""

from pathlib import Path
import re
import statistics
import sys

sys.dont_write_bytecode = True
import dflash2_decode_kv_compact_width2_admission as admission
import dflash2_answer_room_replay as answer_room
import dflash2_primary_33k_generation as geometry
import dflash2_v2_decode_clocks as standard


bank, primary, require, trial = admission.bank, admission.primary, admission.require, admission.trial
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_kv_compact_width2_speed_v3'
ROOT = bank.B / KEY.replace('_', '-')
PREVIOUS = 'eb7e16b4eba4267923f17f07496c4cc7341ac580'
PREVIOUS_KEY = 'dflash2_decode_kv_compact_width2_speed_v1'
NATURAL_REJECTION = 'd57a8fceee612672d612e84a9dc608b56d96f4f3'
NATURAL_REJECTION_KEY = 'dflash2_decode_kv_compact_width2_speed_v2'
WRAP = re.compile(r'(?m)^\[strata\] thinking budget reached \((\d+) tokens\): wrapping up the thinking$')
ORDER = ('long', 'long2', 'long2', 'long', 'long', 'long2')
WORKLOAD, PHASE = 'varied-prose', 'long-generation/varied-prose'
WORKLOAD_ID = 'dflash2_v2_generation_v1'
READ = admission.recovered.READ
BODY = '4105a52cee04afa6e39ec6f3dcfea67e4f68d1af2e860ac40398c18d832b076c'
PLAN = dict(order=list(ORDER), read=READ, request_sha256=BODY, thinking=True, maximum_output=16384,
            previous_checker_failures=[PREVIOUS, NATURAL_REJECTION],
            answer_room_budget=answer_room.BUDGET,
            scope='Use four standard warmups and the original prose request in six independent bench.sh processes. '
                  'Switch only width-two compact decode above the residency threshold. Keep confidence and width four.',
            native_work='Pin the effective expert profile. A natural answer requires one matched native request. '
                        'A server budget wrap requires two reconciled native requests and their inserted tokens. '
                        'Report each prefill clock and preserve paired aggregate clocks.',
            decision='Require the same completion route, matched work and output and a decode win in all three pairs. '
                     'Require median paired '
                     'prefill and client TTFT time ratios at most one. Preserve individual samples.',
            stop='Stop on the first changed request, route, runtime validation, driver or ownership failure. '
                 'Review any broader model qualification separately.')


def historical_request():
    record = bank.previous.historic(admission.recovered.CAPTURE, admission.recovered.CAPTURE_KEY)
    process, = record['processes']
    sample, = [s for s in process['evidence']['samples'] if s['phase'] == PHASE]
    require(record['stage'] == 'closed' and process['complete'] and process['passed'] and process['ownership_closed']
            and not process['fresh_faults'] and sample['generated_tokens'] >= 1024 and sample['reused_tokens'] == 0
            and (sample['read_tokens'], sample['request_sha256']) == (READ, BODY), 'original prose body changed')
    return record, sample


def baseline():
    admitted = admission.validation.committed(bank.RESULT, (admission.KEY,))
    require(admitted == bank.previous.read(admission.ROOT / 'record.json') and admitted['stage'] == 'closed'
            and admitted['complete'] and admitted['passed'] and admitted['ownership_closed']
            and tuple(admitted['outcomes']) == admission.ORDER
            and all(p['passed'] and p['ownership_closed'] and not p['fresh_faults']
                    for p in admitted['outcomes'].values()), 'finish the bounded model admission first')
    _, _, base, _ = admission.inputs(admitted['source_commit'])
    require(all(base[key] == admitted[key] for key in ('boot', 'driver', 'binary', 'native_source_commit',
                                                        'native_build_sha256')),
            'the admitted build or runtime changed')
    historical_request()
    failed = bank.previous.historic(PREVIOUS, PREVIOUS_KEY)
    rejected, = failed['processes']
    require(failed['stage'] == 'failed' and failed['ownership_closed'] and not failed['active']
            and not rejected['passed'] and rejected['ownership_closed'] and not rejected['fresh_faults']
            and rejected['error'] == "RuntimeError('actual startup ranking or per-layer capacity differs')"
            and (rejected['evidence']['samples'][-1]['request_sha256'], failed['binary']) == (BODY, base['binary']),
            'preserve the original checker rejection on this exact executable and input')
    natural = bank.previous.historic(NATURAL_REJECTION, NATURAL_REJECTION_KEY)
    ended, = natural['processes']
    require(natural['stage'] == 'failed' and natural['ownership_closed'] and not natural['active']
            and natural['binary'] == base['binary'] and ended['ownership_closed'] and not ended['fresh_faults']
            and ended['error'] == "RuntimeError('expected one server-side answer-room wrap')",
            'preserve the natural-answer checker rejection on the same build')
    return dict(base, width2_admission_sha256=bank.signature(admitted),
                request_identities={WORKLOAD: [BODY, READ]})


def command(plan):
    root = Path(plan['root'])
    return ['/bin/sh', str(bank.P / 'bench.sh'), '--config', str(root / 'config.json'), '--port', str(plan['port']),
            '--long-generation-only', '--long-generation-workload', WORKLOAD, '--think', '--runs', '1',
            '--workload-id', WORKLOAD_ID, '--fail-fast-engine-error', '--ready-timeout', '600',
            '--out', str(root / 'bench')]


def answer_room_wrap(log):
    budget, maximum = PLAN['answer_room_budget'], PLAN['maximum_output']
    wraps = list(map(int, WRAP.findall(log)))
    require(log.count(f'thinking limited to {budget} of max_tokens {maximum}') == 1
            and log.count('wrapping up the thinking') == len(wraps) <= 1
            and 'closing the thinking once and continuing (reasoning_close_retry)' not in log
            and all(budget <= tokens < maximum for tokens in wraps),
            'invalid budget announcement or unexpected server continuation')
    return wraps[0] if wraps else 0


def native_routes(text, samples, arm, profile):
    require(arm in ORDER and text.count('strata native head DPAS: ready=1 columns=4 layout=canonical') == 1
            and not re.search(r'(?m)^strata mtp: .*loaded|strata loan audit:|strata DFlash2 tap payload:|'
                              r'^strata (?:trace:|decode timing:)', text), 'unexpected DFlash2 route or observer')
    primary.continuation.standard.profiles.check_profile_startup(text, 'original', path=profile)
    headers = list(re.finditer(primary.footer.HEADER, text, re.M))
    clocks = list(answer_room.NATIVE_CLOCK.finditer(text))
    copies = list(re.finditer(primary.footer.COPY, text, re.M))
    client = samples[-1]
    wrapped = client['answer_room_wrap'] != 0
    expected_segments = len(samples) + int(wrapped)
    require(len(headers) == len(clocks) == len(copies) == expected_segments and len(samples) == 5
            and client['phase'] == PHASE and all(text.count('strata serve: ' + label) == expected_segments
                for label in ('KV_COMPACT_WIDTH2', 'KV_COMPACT_WINDOWS', 'KV_COMPACT_REPLAYS')),
            'native request count disagrees with the benchmark completion route')
    native_work, times, compact2_replays = [], [], []
    for index, (header, tick, copy) in enumerate(zip(headers, clocks, copies, strict=True)):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        footer = text[header.end():end]
        require(tick.span() == header.span() and header.end() <= copy.start() < end,
                'invalid native clock or expert footer order')
        counts = dict(zip(geometry.COUNTS, map(int, header.groups()), strict=True))
        pp_ms, tg_ms, checkpoints = map(int, tick.groups())
        w2, = admission.WIDTH2.findall(footer)
        total4, = map(int, trial.WINDOWS.findall(footer))
        used4, = map(int, admission.previous.REPLAYS.findall(footer))
        total2, used2 = map(int, w2)
        long = index >= len(samples) - 1
        read = counts['read_tokens']
        work = dict(zip(primary.footer.COPY_KEYS, map(int, copy.groups()), strict=True))
        require(counts['reused_tokens'] == 0 and counts['prompt_tokens'] == read and checkpoints == 0
                and 0 <= counts['drafts_accepted'] <= counts['drafts_offered']
                and (read > admission.THRESHOLD) == long
                and used4 == (total4 if long else 0) and used2 == (total2 if long and arm == 'long2' else 0),
                'native prefix, drafts or replay differed from the plan')
        row = dict(counts, width2=total2, width4=total4, compact4=used4, expert_work=work)
        if long:
            frame = text[headers[index - 1].end():header.start()]
            require(total2 > 0 and total4 > 0 and pp_ms > 0 and tg_ms > 0 and counts['generated_tokens'] > 0
                    and all(work[k] == 0 for k in primary.footer.COPY_KEYS[:6])
                    and 0 < work['cpu_unique_misses'] <= work['cpu_entries'],
                    'each long segment must exercise both widths and the pinned expert route')
            row['prefill'] = geometry.prefill_route(frame, read)
        else:
            require(all(counts[k] == samples[index][k] for k in geometry.COUNTS),
                    'warmup native and API counters differ')
        native_work.append(row)
        times.append(dict(prompt_ms=pp_ms, decode_ms=tg_ms))
        compact2_replays.append(used2)
    generated = native_work[4:]
    first = generated[0]
    appended = 0
    if wrapped:
        _, answer = generated
        first_output = first['generated_tokens']
        appended = answer['prompt_tokens'] - first['prompt_tokens'] - first_output
        require(client['answer_room_wrap'] <= first_output < PLAN['maximum_output']
                and 0 < appended <= answer_room.MAX_APPEND,
                'server answer continuation does not conserve the prefix and inserted tokens')
    require(first['read_tokens'] == client['read_tokens'] == client['prompt_tokens'] == READ
            and client['reused_tokens'] == 0
            and sum(part['generated_tokens'] for part in generated) + appended == client['generated_tokens']
            and all(sum(part[k] for part in generated) == client[k] for k in ('drafts_accepted', 'drafts_offered'))
            and all(abs(sum(clock[k] for clock in times[4:]) - client[k]) <= 1.1
                    for k in ('prompt_ms', 'decode_ms')),
            'native generation extent, draft work or clocks do not match the API result')
    return dict(native_work=native_work, native_timing_ms=times,
                compact2_replays=compact2_replays, server_wrap_tokens=appended,
                completion_route='answer_room' if wrapped else 'natural')


def routes(text, samples, arm):
    profile = bank.previous.read(ROOT / 'record.json')['expert_ranking']
    return native_routes(text, samples, arm, profile)


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(ORDER)
            and all(p['passed'] and p['complete'] and p['ownership_closed'] and p['native_exit_code'] == 0
                    and not p['fresh_faults'] for p in processes), 'require independent, normally closed model processes')
    pairs = []
    for control, candidate in ((processes[0], processes[1]), (processes[3], processes[2]), (processes[4], processes[5])):
        old, new = (p['evidence']['samples'] for p in (control, candidate))
        work = (*standard.WORK, 'phase', 'run', 'turn')
        matched = all(all(a[k] == b[k] for k in work) for a, b in zip(old, new, strict=True))
        a, b = (p['routes'] for p in (control, candidate))
        same_native = all(a[k] == b[k] for k in (
            'completion_route', 'native_work', 'server_wrap_tokens'))
        pairs.append(dict(matched=matched and same_native,
                          decode_time_ratio=new[-1]['decode_ms'] / old[-1]['decode_ms'],
                          prefill_time_ratio=new[-1]['prompt_ms'] / old[-1]['prompt_ms'],
                          ttft_ratio=new[-1]['ttft_s'] / old[-1]['ttft_s']))
    preserved = all(statistics.median(pair[k] for pair in pairs) <= 1 for k in ('prefill_time_ratio', 'ttft_ratio'))
    improved = all(p['matched'] and p['decode_time_ratio'] < 1 for p in pairs)
    return dict(pairs=pairs, prefill_and_ttft_preserved=preserved, repeated_decode_gain=improved,
                eligible_for_qualification=preserved and improved, adopted=False)


def experiment():
    ctx = trial.reference.jit_experiment()
    old_environment, old_current, old_pins = ctx.environment, ctx.current, ctx.pins
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER, ctx.WORKLOAD_ID = ROOT, KEY, THIS, ORDER, WORKLOAD_ID
    ctx.protocol, ctx.command, ctx.routes, ctx.baseline = PLAN, command, routes, baseline
    reader = bank.basis.core.source.device.load_module('compact_width2_prose_reader', standard.__file__)
    reader.WORKLOAD, reader.PHASE, reader.reference = WORKLOAD, PHASE, historical_request

    def read_suite(root, workload_id):
        evidence = reader.read_subset(root, workload_id)
        sample = evidence['samples'][-1]
        require(sample['read_tokens'] == READ and sample['request_sha256'] == BODY
                and sample['generated_tokens'] >= 1024 and sample['drafts_offered'] >= 256,
                'require the original prose and sustained generation')
        server_log, = (root / 'tmp').glob('strata-bench-*.log')
        log = server_log.read_text()
        sample['answer_room_wrap'] = answer_room_wrap(log)
        sample['workload'] = WORKLOAD
        return evidence

    def environment(row, plan):
        env = old_environment(row, plan)
        require(trial.FLAG not in env and 'STRATA_TRACE' not in env, 'unexpected inherited selector or trace')
        return dict(env, **{trial.FLAG: plan['arm']})

    def current(row):
        normalized = [{k: v.replace(plan['root'], '<case>') for k, v in environment(row, plan).items() if k != trial.FLAG}
                      for plan in row['plans']]
        require(all(x == normalized[0] for x in normalized), 'another setting changed between serving arms')
        return old_current(row)

    ctx.environment, ctx.current = environment, current
    ctx.pins = trial.reference.previous.context.pin_reader(old_pins,
        (THIS, admission.THIS, admission.build.THIS, admission.recovered.THIS, geometry.THIS, standard.THIS,
         answer_room.THIS, answer_room.dossier.THIS))
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = read_suite, decision
    return ctx


if __name__ == '__main__':
    primary.clock.main(experiment())
