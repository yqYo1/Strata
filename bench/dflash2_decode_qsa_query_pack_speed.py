"""Compare query packing on the standard 96K DFlash2 code request."""

from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True
import dflash2_decode_qsa_query_pack_admission as admission


bank, primary, basis, require = admission.bank, admission.primary, admission.basis, admission.require
continuation, retained = primary.continuation, primary.retained
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_qsa_query_pack_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
REFERENCE, PACKED = admission.REFERENCE, admission.PACKED
ORDER = (REFERENCE, PACKED, PACKED, REFERENCE)
WORKLOAD = 'regular-code'
READ = 96204
BODY = '061e8dbcbdcbb6952b8b5adf3fadf8d44e10ec98bc14808d6d4de98e79ac1bcd'
WORK = ('phase', 'request_sha256', 'prompt_tokens', 'read_tokens', 'reused_tokens',
        'generated_tokens', 'drafts_accepted', 'drafts_offered')
PREFILL_WORK = ('residual_gpu_rows', 'direct_pieces', 'kv', 'bank_h2d_requested_bytes', 'placement_preserved')
PLAN = dict(order=list(ORDER), workload=WORKLOAD, read=READ, request_sha256=BODY,
            input_case=continuation.INPUT_CASE,
            scope='Two independent counterbalanced pairs with the same binary and four official warmups. '
                  'Switch only the width-four DFlash2 query copy before each process starts.',
            clocks='Verify the frozen 96K thinking request and actual width-four captures. Report graph '
                   'setup, sustained decode, prefill and client TTFT independently.',
            decision='Advance only if both pairs improve decode at matched work with identical '
                     'reasoning and answer hashes, and the median paired prefill time and TTFT '
                     'ratios are at most one. Keep individual samples. '
                     'Agent sessions, prose, physical context and RESTORE qualify separately.',
            stop='Stop on any changed work input, incorrect executed route, invalid clock, ownership or validation failure.')


def baseline():
    reference = retained.baseline()
    native, identity = admission.native_build()
    short = basis.validation.committed(bank.RESULT, (admission.KEY,))
    engine = native['binaries']['strata']
    fixture = native['binaries'][admission.build.QSA_FIXTURE]
    binaries = tuple(engine if arm in (REFERENCE, PACKED) else fixture for arm in admission.ORDER)
    require(short == bank.previous.read(admission.ROOT / 'record.json') and retained.closed(short, 'closed')
            and short['native_source_commit'] == native['native_source_commit'] and short['build_sha256'] == identity
            and native['base_binary'] == reference['binary'] and native['base_build_sha256'] == reference['native_build_sha256']
            and short['boot'] == reference['boot'] and short['driver'] == reference['driver']
            and tuple(short['outcomes']) == admission.ORDER
            and short['graph_decision'] == admission.graph_decision(short['outcomes'])
            and short['graph_decision']['eligible']
            and all(short['outcomes'][arm]['passed'] and short['outcomes'][arm]['ownership_closed']
                    and short['outcomes'][arm]['native_exit_code'] == 0 and not short['outcomes'][arm]['fresh_faults']
                    and case['arm'] == arm and case['binary'] == binary
                    for case, arm, binary in zip(short['cases'], admission.ORDER, binaries, strict=True)),
            'require the completed fixture and short parity on this exact build')
    reference['fallback_physical_context_sha256'] = reference.pop('physical_context_sha256')
    return dict(reference, binary=engine, native_source_commit=native['native_source_commit'],
                native_build_sha256=identity, admission_sha256=bank.signature(short))


def read_subset(root, workload_id):
    evidence = continuation.read_complete_suite(root, workload_id, workloads=(WORKLOAD,))
    sample, = (v for v in evidence['samples'] if v.get('workload') == WORKLOAD)
    require(sample['read_tokens'] == READ and sample['request_sha256'] == BODY and sample['reused_tokens'] == 0
            and sample['generated_tokens'] >= 1024 and sample['drafts_offered'] >= 256,
            'the counted long input or its decode evidence changed')
    return evidence


def routes(text, samples, arm):
    checked = primary.routes(text, samples, 'dflash2', workloads=(WORKLOAD,))
    return dict(checked, captures=admission.capture_routes(text, arm))


def counterbalanced_pairs(processes, order):
    require(len(order) == 4 and tuple(p['arm'] for p in processes) == order
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(order)
            and all(p['passed'] and p['complete'] and p['ownership_closed'] and p['native_exit_code'] == 0
                    and not p['fresh_faults'] for p in processes), 'require the four independent model processes')
    return ((processes[0], processes[1]), (processes[3], processes[2]))


def compare_workload(process_pairs, workload):
    pairs = []
    for reference, candidate in process_pairs:
        old, new = (p['evidence']['samples'] for p in (reference, candidate))
        matched = all(all(x[key] == y[key] for key in WORK) for x, y in zip(old, new, strict=True))
        a, b = (p['routes'][workload] for p in (reference, candidate))
        x, y = (next(s for s in samples if s.get('workload') == workload) for samples in (old, new))
        pairs.append(dict(matched_work=matched and a['expert_work'] == b['expert_work'],
                          matched_prefill=all(a[key] == b[key] for key in PREFILL_WORK),
                          same_output=all(x[key] == y[key] for key in ('output_sha256', 'reasoning_sha256')),
                          decode_time_ratio=y['decode_ms'] / x['decode_ms'],
                          prefill_time_ratio=y['prompt_ms'] / x['prompt_ms'], ttft_ratio=y['ttft_s'] / x['ttft_s']))
    repeated_gain = all(pair['matched_work'] and pair['matched_prefill'] and pair['decode_time_ratio'] < 1 for pair in pairs)
    outputs_kept = all(pair['same_output'] for pair in pairs)
    prefill_kept = all(statistics.median(pair[key] for pair in pairs) <= 1 for key in ('prefill_time_ratio', 'ttft_ratio'))
    return dict(pairs=pairs, repeated_decode_gain=repeated_gain, prefill_and_ttft_preserved=prefill_kept,
                outputs_preserved=outputs_kept,
                eligible_for_qualification=repeated_gain and prefill_kept and outputs_kept, adopted=False)


def decision(processes):
    return compare_workload(counterbalanced_pairs(processes, ORDER), WORKLOAD)


def experiment():
    ctx = primary.experiment()
    original_environment, original_current, original_pins = ctx.environment, ctx.current, ctx.pins
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.baseline, ctx.protocol, ctx.routes = baseline, PLAN, routes
    ctx.command = lambda plan: [*continuation.command(plan), '--long-generation-workload', WORKLOAD]
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = read_subset, decision

    def environment(row, plan):
        env = original_environment(row, plan)
        require(admission.FLAG not in env and admission.build.TRIM_FLAG not in env,
                'unexpected inherited query packing or drafter trimming setting')
        return dict(env, **{admission.FLAG: str(int(plan['arm'] == PACKED))})

    def current(row):
        normalized = [{key: value.replace(plan['root'], '<process>') for key, value in environment(row, plan).items()
                       if key != admission.FLAG} for plan in row['plans']]
        require(all(env == normalized[0] for env in normalized), 'another native setting changes between the arms')
        return original_current(row)

    def pins(revision):
        values = original_pins(revision)
        for name in (THIS, admission.THIS, admission.suite.THIS, admission.build.THIS):
            require((bank.P / name).read_bytes() == basis.validation.git('show', f'{revision}:{name}'),
                    'commit the exact query packing comparison input ' + name)
            values[name] = bank.sha(bank.P / name)
        return values

    ctx.environment, ctx.current, ctx.pins = environment, current, pins
    return ctx


if __name__ == '__main__':
    primary.clock.main(experiment())
