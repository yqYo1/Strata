"""Compare draft confidence on the retained B570 JIT route."""

from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True
import dflash2_decode_cpu_top5_speed as top_five
import dflash2_prefill_dual_aot_continuation as retained
import dflash2_primary_33k_generation as screen


bank, basis, clock, require = screen.bank, screen.basis, screen.clock, screen.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_confidence_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
REFERENCE = '0.6'
WIDER = '0.35'
ORDER = (REFERENCE, WIDER, WIDER, REFERENCE)
CONF = '--draft-conf'
PLAN = dict(screen.PLAN, order=list(ORDER),
    scope='Run the original 33K code and prose prompts in two counterbalanced pairs on one retained JIT binary. '
          'Keep spec4, all ten experts, the prefill geometry and the runtime settings fixed. Vary only draft confidence.',
    admission='Check the resolved and executed args, model assets, exact prompts, visible answers and actual '
              'prefill work. Require one native generation per measured request for this screen.',
    evidence='Carry draft acceptance, offered share of the width-four budget, output per verifier window, '
             'native decode rate, TTFT, prompt time and complete client latency separately.',
    decision='Advance a workload for quality and broader checks when both pairs improve decode rate and '
             'client completion time. Report the matched prompt and TTFT ratios. This stage does not adopt a threshold.')


def baseline():
    complete = basis.validation.committed(bank.RESULT, (top_five.KEY,))
    require(complete['stage'] in ('closed', 'failed') and complete['ownership_closed'] and not complete['active'],
            'close the live CPU top-five comparison first')
    previous = basis.validation.committed(bank.RESULT, (screen.KEY,))
    require(previous == bank.previous.historic('d808419b4', screen.KEY) and previous['stage'] == 'closed'
            and previous['complete'] and previous['ownership_closed'] and previous['passed']
            and not previous['decision']['weak_band_screen'], 'require the original 33K confidence-on screen')
    base = retained.closed_jit_baseline()
    args = base['validated_dflash2_args']
    require(args.count(CONF) == 1 and args[args.index(CONF) + 1] == REFERENCE
            and args[args.index('--spec') + 1] == '4' and args[args.index('--pcie-frac') + 1] == '0',
            'require the matched spec4 confidence-on launch')
    return dict(base, confidence_screen_sha256=bank.signature(previous))


def draft_yield(sample):
    emitted, accepted, offered = (sample[k] for k in ('generated_tokens', 'drafts_accepted', 'drafts_offered'))
    first = max(emitted - accepted, 1 + (offered + 2) // 3)
    last = emitted - accepted + 4
    require(0 <= accepted <= offered and offered >= 256 and first <= last and first > 1,
            'draft counts exceed the spec4 window bounds')
    return dict(accepted=accepted, offered=offered, acceptance=accepted / offered,
                offered_capacity_fraction=[offered / (3 * (n - 1)) for n in (last, first)],
                outputs_per_window=[emitted / n for n in (last, first)])


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER and all(p['passed'] and p['complete']
            and p['ownership_closed'] and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in processes)
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(ORDER),
            'require all independent terminal processes')
    work = {name: [] for name in screen.EXPECTED}
    for left, right in zip(processes[::2], processes[1::2], strict=True):
        stock, wider = (left, right) if left['arm'] == REFERENCE else (right, left)
        top_five.matched(stock['evidence']['samples'], wider['evidence']['samples'])
        for name in work:
            a, b = (next(s for s in p['evidence']['samples'] if s.get('workload') == name) for p in (stock, wider))
            rates = [p['evidence']['decode_rates'][name] for p in (stock, wider)]
            paths = [{k: v for k, v in p['routes'][name].items() if k != 'expert_work'} for p in (stock, wider)]
            require(paths[0] == paths[1], 'the timed prefill dispatch changed')
            work[name].append(dict(tg=rates, tg_ratio=rates[1] / rates[0],
                completion_ratio=b['total_s'] / a['total_s'], prefill_ratio=b['prompt_ms'] / a['prompt_ms'],
                ttft_ratio=b['ttft_s'] / a['ttft_s'], output_tokens=[a['generated_tokens'], b['generated_tokens']],
                drafts=[draft_yield(a), draft_yield(b)]))
    summary = {name: dict(tg_geomean=statistics.geometric_mean(p['tg_ratio'] for p in pairs),
                          eligible=all(p['tg_ratio'] > 1 and p['completion_ratio'] <= 1 for p in pairs))
               for name, pairs in work.items()}
    return dict(workloads=work, summary=summary, adopted=False)


def experiment():
    ctx = retained.jit_experiment()
    base_config, base_current = ctx.configuration, ctx.current
    base_pins = top_five.experiment().pins
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER, ctx.protocol = ROOT, KEY, THIS, ORDER, PLAN
    ctx.WORKLOAD_ID, ctx.command, ctx.baseline = screen.WORKLOAD_ID, screen.command, baseline

    def configuration(row, plan):
        cfg = base_config(row, dict(plan, arm='dflash2'))
        args = list(cfg['args'])
        require(args.count(CONF) == 1 and args[args.index(CONF) + 1] == REFERENCE, 'the launch reference changed')
        args[args.index(CONF) + 1] = plan['arm']
        cfg = dict(cfg, args=args, user_args=[*cfg['user_args'], CONF, plan['arm']])
        server = retained.primary.speed.generation.model.server
        require(server.engine_args(cfg, exe=cfg['exe'], announce=False) == args,
                'the server did not preserve the sole draft-confidence change')
        return cfg

    def current(row):
        launch = [ctx.environment(row, p) for p in row['plans']]
        normalized = [{k: v.replace(p['root'], '<process>') for k, v in env.items()}
                      for p, env in zip(row['plans'], launch, strict=True)]
        require(all(env == normalized[0] and top_five.admission.FLAG not in env for env in normalized),
                'another runtime setting changed')
        return base_current(row)

    def routes(log, samples, arm):
        require(arm in ORDER and not top_five.admission.OMITTED.search(log), 'the decode layout or arm changed')
        return screen.routes(log, samples, 'dflash2')

    ctx.configuration, ctx.current, ctx.routes = configuration, current, routes
    ctx.match_samples = top_five.matched
    ctx.pins = retained.previous.context.pin_reader(base_pins, (THIS, screen.THIS))
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = screen.read_suite, decision
    return ctx


if __name__ == '__main__':
    clock.main(experiment())
