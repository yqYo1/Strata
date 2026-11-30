"""Measure the existing live-prefix path at the server's answer-room transition."""

import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_primary_methods_dossier as dossier


bank, basis, clock, require = dossier.bank, dossier.basis, dossier.clock, dossier.require
primary, standard = dossier.primary, dossier.standard
footer = primary.footer
KEY = 'dflash2_answer_room_replay_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORDER = ('live', 'control')
CONTROL_COMMIT = '3d46dfcb448053d94b1b8f1015ca93216ea4b9d1'
BUDGET = 12288
MAX_APPEND = 64
CACHE = {'live': '1', 'control': '0'}
NATIVE_CLOCK = re.compile(r'^strata serve: prompt \d+ tokens = \d+ reused \+ \d+ read in (\d+) ms '
                          r'\([\d.]+ tok/s\), \d+ generated in (\d+) ms \([\d.]+ tok/s\), '
                          r'drafts accepted \d+ of \d+, (\d+) checkpoints$', re.M)
PLAN = dict(dossier.PLAN, order=list(ORDER), observed_replay_commit=CONTROL_COMMIT,
    scope='Two independent processes with the exact dossier wire body and retained binary. Run live then '
          'control. Change --prompt-cache alone from 0 to 1. Keep periodic checkpoints, turn markers and '
          'conversation caching disabled. Require the same initial fresh route in both processes.',
    admission='A single API request must complete the documented answer-room wrap with two owned native '
              'generations. Reconcile first extent, both native clocks, drafts and appended server tokens. '
              'Keep separate first-prefill, answer-prefill, decode and client TTFT clocks.',
    decision='The live-prefix mechanism passes when the control rereads the full answer prompt and the '
             'candidate reads at most 64 fresh tokens after the wrap, with lower answer-prefill time. '
             'Report any differences in generated and expert work. A pair is a mechanism screen. '
             'Repeats and independent request/agent correctness remain separate.')


def baseline():
    row = dossier.baseline()
    failed = bank.previous.historic(CONTROL_COMMIT, dossier.KEY)
    require(basis.validation.committed(bank.RESULT, (dossier.KEY,)) == failed
            and failed['stage'] == 'failed' and failed['ownership_closed'] and not failed['active']
            and all(failed[k] == row[k] for k in ('binary', 'native_source_commit', 'native_build_sha256',
                                                  'native_validation_probe', 'validated_dflash2_args')),
            'retain the original failed screen on the same serving configuration')
    return row


def cache_args(args, cache):
    args = list(args)
    require(args.count('--prompt-cache') == 1 and args[args.index('--prompt-cache') + 1] == '0',
            'expected the original cache-disabled configuration')
    args[args.index('--prompt-cache') + 1] = cache
    return args


def configuration(row, plan):
    cfg = primary.speed.generation.configuration(row, plan)
    args = cfg['args']
    for name, expected in (('--prompt-cache-every', '0'), ('--conversation-cache-mib', '0'), ('--turn-token', '-1')):
        require(args.count(name) == 1 and args[args.index(name) + 1] == expected,
                'keep checkpoint and conversation caching disabled')
    value = CACHE[plan['arm']]
    cfg.update(args=cache_args(args, value), user_args=cache_args(cfg['user_args'], value))
    server = primary.speed.generation.model.server
    require(server.engine_args(cfg, exe=cfg['exe'], announce=False) == cfg['args'],
            'effective native arguments differ from the planned single cache change')
    return cfg


def read_suite(root, workload_id):
    result = dossier.read_suite(root, workload_id)
    server_log, = (root / 'tmp').glob('strata-bench-*.log')
    text = server_log.read_text()
    require(text.count(f'thinking limited to {BUDGET} of max_tokens {dossier.MAX_OUTPUT}') == 1
            and text.count(f'thinking budget reached ({BUDGET} tokens): wrapping up the thinking') == 1,
            'require the observed answer-room transition on the owned server')
    return dict(result, answer_room_budget=BUDGET)


def native_segments(text, samples, arm):
    require(arm in CACHE and text.count('strata native head DPAS: ready=1 columns=4 layout=canonical') == 1
            and not re.search(r'(?m)^strata mtp: .*loaded|strata loan audit:|strata DFlash2 tap payload:|'
                              r'^strata (?:trace:|decode timing:)', text), 'unexpected DFlash2 route or observer')
    primary.continuation.standard.profiles.check_profile_startup(text, 'original')
    heads = list(re.finditer(footer.HEADER, text, re.M))
    clocks = list(NATIVE_CLOCK.finditer(text))
    copies = list(re.finditer(footer.COPY, text, re.M))
    require(len(heads) == len(clocks) == len(copies) == len(samples) + 1
            and samples[-1]['phase'] == dossier.PHASE, 'expected four warmups and two native answer-room segments')
    phases = []
    for i, (head, tick, copy) in enumerate(zip(heads, clocks, copies, strict=True)):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        require(tick.span() == head.span() and head.end() <= copy.start() < end,
                'native request footer order or clock differs')
        counts = dict(zip(standard.COUNTS, map(int, head.groups()), strict=True))
        prompt, reused, read, generated, accepted, offered = map(int, head.groups())
        pp_ms, tg_ms, checkpoints = map(int, tick.groups())
        require(reused + read == prompt and 0 <= accepted <= offered and checkpoints == 0,
                'native prefix or draft counts differ')
        if i < len(samples) - 1:
            require(all(counts[k] == samples[i][k] for k in standard.COUNTS)
                    and not reused, 'the native warmup must match the fresh API request')
            continue
        frame = text[heads[i - 1].end():head.start()]
        work = dict(zip(footer.COPY_KEYS, map(int, copy.groups()), strict=True))
        require(all(work[k] == 0 for k in footer.COPY_KEYS[:6])
                and 0 < work['cpu_unique_misses'] <= work['cpu_entries']
                and read > 0 and pp_ms > 0 and tg_ms > 0 and generated > 0, 'unexpected native work or phase clock')
        if not reused:
            route = standard.prefill_route(frame, read)
        else:
            require('strata prefill: layer-major candidate, ' not in frame
                    and 'strata MoE expert bank complete: ' not in frame, 'live suffix entered full prefill')
            route = dict(layer_major=False, bank_h2d_requested_bytes=0)
        tap = primary.speed.workspace.one(frame, 'strata DFlash2: eager, ')
        require(tap['cold_prefix'] in ('0', '1') and int(tap['vram_bytes']) > 0, 'DFlash2 tap admission missing')
        phases.append(dict(counts, prompt_ms=pp_ms, decode_ms=tg_ms, route=route, expert_work=work,
                           tap_rows=int(tap['prompt_tail_rows']), cold_prefix=tap['cold_prefix'] == '1'))
    first, answer = phases
    api = samples[-1]
    appended = answer['prompt_tokens'] - first['prompt_tokens'] - first['generated_tokens']
    require(first['prompt_tokens'] == first['read_tokens'] == api['read_tokens'] == dossier.READ
            and first['reused_tokens'] == api['reused_tokens'] == 0
            and BUDGET <= first['generated_tokens'] < dossier.MAX_OUTPUT
            and 0 < appended <= MAX_APPEND
            and sum(p['generated_tokens'] for p in phases) + appended == api['generated_tokens']
            and all(sum(p[k] for p in phases) == api[k] for k in ('drafts_accepted', 'drafts_offered'))
            and all(abs(sum(p[k] for p in phases) - api[k]) <= 1.1 for k in ('prompt_ms', 'decode_ms')),
            'native segments do not reconcile with the single API request')
    return dict(initial=first, answer=answer, server_wrap_tokens=appended)


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER and all(
        p['complete'] and p['passed'] and p['ownership_closed'] and p['native_exit_code'] == 0
        and not p['fresh_faults'] for p in processes), 'require two closed processes in paired order')
    live, control = (p['routes'] for p in processes)
    a, b = live['answer'], control['answer']
    same_prefill = live['initial']['route'] == control['initial']['route']
    matched_decode = all(tuple(live[phase][k] for k in
        ('generated_tokens', 'drafts_accepted', 'drafts_offered', 'expert_work')) == tuple(control[phase][k] for k in
        ('generated_tokens', 'drafts_accepted', 'drafts_offered', 'expert_work')) for phase in ('initial', 'answer'))
    return dict(same_initial_prefill_work=same_prefill, matched_decode_work=matched_decode,
                answer_prefill_saved_ms=b['prompt_ms'] - a['prompt_ms'],
                answer_reads_removed=b['read_tokens'] - a['read_tokens'],
                live_prefix_screen=same_prefill and 0 < a['read_tokens'] <= MAX_APPEND
                    and a['reused_tokens'] > 0 and not b['reused_tokens'] and a['prompt_ms'] < b['prompt_ms'],
                api_decode_tps={p['arm']: p['evidence']['decode_rates'][dossier.WORKLOAD] for p in processes},
                client_ttft_s={p['arm']: p['evidence']['samples'][-1]['ttft_s'] for p in processes},
                adopted=False)


def experiment():
    ctx = dossier.experiment()
    original_pins = ctx.pins
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.baseline, ctx.configuration, ctx.routes, ctx.protocol = baseline, configuration, native_segments, PLAN
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = read_suite, decision

    def pins(revision):
        values = original_pins(revision)
        file = bank.P / THIS
        require(file.read_bytes() == basis.validation.git('show', revision + ':' + THIS),
                'commit the exact answer-room comparison and parser')
        values[THIS] = bank.sha(file)
        return values

    ctx.pins = pins
    return ctx


if __name__ == '__main__':
    clock.main(experiment())
