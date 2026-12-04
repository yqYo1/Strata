"""Compare adding width-two compact KV on the original 33K thinking request."""

from pathlib import Path
import re
import statistics
import sys

sys.dont_write_bytecode = True
import dflash2_decode_kv_compact_width2_admission as admission
import dflash2_primary_33k_generation as geometry
import dflash2_v2_decode_clocks as standard


bank, primary, require, trial = admission.bank, admission.primary, admission.require, admission.trial
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_kv_compact_width2_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('long', 'long2', 'long2', 'long', 'long', 'long2')
WORKLOAD, PHASE = 'varied-prose', 'long-generation/varied-prose'
WORKLOAD_ID = 'dflash2_v2_generation_v1'
READ = admission.recovered.READ
BODY = '4105a52cee04afa6e39ec6f3dcfea67e4f68d1af2e860ac40398c18d832b076c'
PLAN = dict(order=list(ORDER), read=READ, request_sha256=BODY, thinking=True, maximum_output=16384,
            scope='Use four standard warmups and the original prose request in six independent bench.sh processes. '
                  'Switch only width-two compact decode above the residency threshold. Keep confidence and width four.',
            decision='Require matched work and output and a decode win in all three pairs. Require median paired '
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
    return dict(base, width2_admission_sha256=bank.signature(admitted),
                request_identities={WORKLOAD: [BODY, READ]})


def command(plan):
    root = Path(plan['root'])
    return ['/bin/sh', str(bank.P / 'bench.sh'), '--config', str(root / 'config.json'), '--port', str(plan['port']),
            '--long-generation-only', '--long-generation-workload', WORKLOAD, '--think', '--runs', '1',
            '--workload-id', WORKLOAD_ID, '--fail-fast-engine-error', '--ready-timeout', '600',
            '--out', str(root / 'bench')]


def routes(text, samples, arm):
    checked = geometry.routes(text, samples, 'dflash2', workloads=(WORKLOAD,))
    headers = list(re.finditer(primary.footer.HEADER, text, re.M))
    require(len(headers) == len(samples) == 5 and all(text.count('strata serve: ' + label) == 5 for label in (
        'KV_COMPACT_WIDTH2', 'KV_COMPACT_WINDOWS', 'KV_COMPACT_REPLAYS')), 'require one actual replay footer per request')
    counts = []
    for index, (header, sample) in enumerate(zip(headers, samples, strict=True)):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        footer = text[header.end():end]
        w2, = admission.WIDTH2.findall(footer)
        total4, = map(int, trial.WINDOWS.findall(footer))
        used4, = map(int, admission.previous.REPLAYS.findall(footer))
        total2, used2 = map(int, w2)
        long = index == 4
        require(sample['reused_tokens'] == 0 and (sample['read_tokens'] > admission.THRESHOLD) == long
                and used4 == (total4 if long else 0) and used2 == (total2 if long and arm == 'long2' else 0),
                'replay differed from the same-image width policy')
        counts.append(dict(width2=total2, width4=total4, compact4=used4))
    require(counts[-1]['width2'] > 0 and counts[-1]['width4'] > 0, 'sustained workload must exercise both widths')
    checked[WORKLOAD]['replays'] = counts
    return checked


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
        pairs.append(dict(matched=matched and control['routes'] == candidate['routes'],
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
        (THIS, admission.THIS, admission.build.THIS, admission.recovered.THIS, geometry.THIS, standard.THIS))
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = read_suite, decision
    return ctx


if __name__ == '__main__':
    primary.clock.main(experiment())
