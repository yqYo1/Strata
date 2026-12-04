"""Screen exact thinking workloads for weak draft agreement at confidence 0.6."""

from dataclasses import replace
from functools import partial
import hashlib
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_primary_33k_generation as ordinary
import dflash2_reconciliation_model as model
from dflash2_weak_workloads import CASES, SETTLEMENT_CASE, validate_answer, validate_settlement_answer
from serve.frontend import ChatTemplate
from strata_tokenizer import Tokenizer


bank, basis, require = model.bank, model.basis, model.require
client = model.client
retained = model.primary.retained
THIS = str(Path(__file__).resolve().relative_to(bank.P))
FIXTURE = 'bench/dflash2_weak_workloads.py'
SEEDS = (1, 2, 3)
SCREEN_ORDER = ('contradiction-audit', 'revision-review')
MIN_OFFERS = 256
CONTEXT_RESERVE = client.long_generation.CONTEXT_RESERVE
TOKENIZER_FILES = ('chat_template.jinja', 'vocab.json', 'merges.txt', 'token_type.json', 'tokenizer.json')
MIN_INPUT = 32768
V1_CONTRADICTION = '138cf5b36'
V1_KEY = 'dflash2_weak-contradiction-audit-seed1_model_v1'
QUALITY_ORDER = ('stock', 'cpu-top5')
QUALITY_MARKER = re.compile(r'^strata serve: DFLASH2_CPU_TOP5_DELAYED start_after_outputs=(\d+) omitted_entries=(\d+)$', re.M)


def key(name, seed):
    return f'dflash2_weak-{name}-seed{seed}_model_v2'


def workload(name, seed):
    # Recover the template and vocabulary from the tested primary image's record.
    speed = model.primary.speed
    selected = bank.previous.read(speed.ROOT / 'record.json')
    require(basis.compact(selected) == bank.previous.historic(retained.TIMING, speed.KEY),
            'the retained model assets do not match the committed timing receipt')
    tokenizer = Path(selected['configuration']['tokenizer'])
    paths = {entry: tokenizer / entry for entry in TOKENIZER_FILES}
    assets = selected['model_assets']
    require(all(bank.sha(path) == assets[str(path)]['sha256'] for path in paths.values()),
            'the selected tokenizer assets changed')
    plan = client.long_generation.sampling_plan('qwen-thinking', seed)
    parameters = client.long_generation.sampling_request(plan, 0)
    build = CASES[name]
    answer_validator = validate_answer
    if name == SETTLEMENT_CASE:
        build = partial(build, seed)
        answer_validator = validate_settlement_answer
    messages = build()['messages']
    body = client.chat_body(messages, model.reconciliation.OUTPUT_CAP, True, request_overrides=parameters)
    template = ChatTemplate(paths['chat_template.jinja'])
    text = template.render(messages, reasoning_effort=body['reasoning_effort'], **body['chat_template_kwargs'])
    vocab = bank.previous.read(paths['vocab.json'])
    tokens = [None] * len(vocab)
    for token, i in vocab.items():
        tokens[i] = token
    cfg = bank.previous.read(paths['tokenizer.json'])
    tok = Tokenizer(tokens, paths['merges.txt'].read_text(encoding='utf-8').split('\n'),
                    bank.previous.read(paths['token_type.json']), cfg['pre'], cfg['special_ids'])
    ids = tok.encode(text, parse_special=True)
    input_tokens = len(ids)
    require(text.endswith('<think>\n') and tok.decode(ids) == text, 'thinking prompt does not round trip')
    require(MIN_INPUT <= input_tokens and input_tokens + body['max_tokens'] + CONTEXT_RESERVE <= model.CONTEXT,
            'weak workload does not fit the fresh-input and context envelope')
    wire = hashlib.sha256(json.dumps(body).encode()).hexdigest()
    case = model.reconciliation.Workload(f'weak-{name}-seed{seed}', input_tokens, wire, FIXTURE,
                                        build, answer_validator, tuple(parameters.items()))
    return case, dict(rendered_sha256=hashlib.sha256(text.encode()).hexdigest(), sampling=plan)


def previous_case(name, seed, selected):
    row = basis.validation.committed(bank.RESULT, (key(name, seed),))
    case, proof = workload(name, seed)
    require(retained.closed(row, 'closed') and row['plan']['wire_sha256'] == case.wire_sha256
            and row['plan']['input_tokens'] == case.input_tokens and row['plan']['prompt'] == proof
            and all(row[k] == selected[k] for k in ('binary', 'native_source_commit', 'native_build_sha256',
                                                    'validated_dflash2_args', 'physical_context_sha256')),
            'previous weak workload or exact native reference changed')
    return row['decision']


def first_screen(selected):
    row = bank.previous.historic(V1_CONTRADICTION, V1_KEY)
    process, = row['processes']
    metrics = decision([process])
    require(row['stage'] == 'failed' and not row['passed'] and row['ownership_closed'] and not row['active']
            and process['error'] == "RuntimeError('require fresh long prefill before DFlash2')"
            and process['ownership_closed'] and not process['fresh_faults']
            and all(row[k] == selected[k] for k in ('binary', 'native_source_commit', 'native_build_sha256',
                                                    'validated_dflash2_args', 'physical_context_sha256'))
            and (metrics['native_generated'], metrics['accepted'], metrics['offered']) == (8433, 5364, 6108)
            and metrics['eligible'] and not metrics['weak'],
            'require the original closed route-check refusal and preserved strong-agreement observation')
    return dict(record=V1_CONTRADICTION, native_generated=metrics['native_generated'],
                accepted=metrics['accepted'], offered=metrics['offered'])


def decision(processes, previous=()):
    process, = processes
    evidence = process['evidence']
    observation = evidence['observation']
    sample, = evidence['samples']
    generated = observation['native_generated']
    accepted, offered = (sample[k] for k in ('drafts_accepted', 'drafts_offered'))
    eligible = (observation['native_generation_long_enough'] and observation['answer_correct']
                and observation['eligibility']['speed_eligible'] and sample['finish_reason'] == 'stop'
                and offered >= MIN_OFFERS)
    current = dict(eligible=eligible, weak=eligible and 5 * accepted <= 2 * offered,
                   accepted=accepted, offered=offered, native_generated=generated,
                   draft_offers_per_native_output=offered / generated if generated else None,
                   native_tg=observation['native_tg'], client_ttft_s=sample['ttft_s'])
    rows = (*previous, current)
    offers = sum(row['offered'] for row in rows)
    return dict(current, confirmation=dict(eligible_samples=sum(row['eligible'] for row in rows),
                                          accepted_over_offered=sum(row['accepted'] for row in rows) / offers if offers else None,
                                          confirmed=len(rows) == len(SEEDS) and all(row['weak'] for row in rows)))


def experiment(name, seed):
    case, proof = workload(name, seed)
    protocol = dict(model.PLAN, input_tokens=case.input_tokens, wire_sha256=case.wire_sha256,
                    prompt=proof, screen_order=list(SCREEN_ORDER), seeds=list(SEEDS), min_offers=MIN_OFFERS,
                    draft_confidence='0.6', spec_width='4',
                    scope='Two independent frozen tasks on the retained primary image without request warmup. '
                          'The original contradiction request closed with strong agreement and a route-check refusal. '
                          'Screen the independent revision request with the repaired ordinary-prefill evidence reader.',
                    acceptance='Match the fixed wire and live fresh count. Require visible oracle success, stop finish, '
                               'at least 1024 native outputs and 256 native offers. Confirm <=40% accepted per '
                               'independent process and retain all eligible and ineligible observations.',
                    ordinary_prefill='Require the mode-10 fallback, BF16 residuals in VRAM, checked expert bank '
                                     'and observed direct attention writes before the first native request footer.')
    if name == SETTLEMENT_CASE:
        cohort = {}
        for sample_seed in SEEDS:
            member, member_proof = (case, proof) if sample_seed == seed else workload(name, sample_seed)
            cohort[str(sample_seed)] = dict(input_tokens=member.input_tokens, wire_sha256=member.wire_sha256,
                                            rendered_sha256=member_proof['rendered_sha256'])
        require(len({m['wire_sha256'] for m in cohort.values()}) == len(SEEDS),
                'each settlement trial needs its own frozen request')
        protocol.update(screen_order=[SETTLEMENT_CASE], frozen_cohort=cohort,
                        scope='Three prespecified settlement ledgers on the retained primary image. '
                              'Keep every independently completed seed, including wrong answers and high agreement. '
                              'Advance through the frozen seed order regardless of observed draft acceptance.')
    earlier = []
    ctx = model.experiment(case, source=THIS, protocol=protocol, decide=lambda rows: decision(rows, earlier))
    ctx.KEY = key(name, seed)
    ctx.ROOT = bank.B / ctx.KEY.replace('_', '-')
    base, configuration, route, pins = ctx.baseline, ctx.configuration, ctx.routes, ctx.pins

    def baseline():
        selected = base()
        args = selected['validated_dflash2_args']
        require(all(args.count(option) == 1 and args[args.index(option) + 1] == value
                    for option, value in (('--draft-conf', '0.6'), ('--spec', '4'))),
                'use the retained DFlash2 offer filter and width')
        earlier.clear()
        if name != SETTLEMENT_CASE and (name != SCREEN_ORDER[0] or seed > 1):
            selected['first_screen_v1'] = first_screen(selected)
        if seed > 1:
            earlier.extend(previous_case(name, s, selected) for s in SEEDS if s < seed)
            if name != SETTLEMENT_CASE:
                require(earlier[0]['weak'], 'the first request did not qualify for independent weak repeats')
        return selected

    def checked_configuration(row, plan):
        cfg = configuration(row, plan)
        require(cfg.get('answer_room') is not False, 'keep configured answer room enabled')
        return cfg

    def checked_route(log, samples, arm):
        result = route(log, samples, arm)
        header = re.search(model.footer.HEADER, log, re.M)
        require(header is not None, 'require the native request boundary before reading the prefill route')
        return dict(result, prefill=ordinary.prefill_route(log[:header.start()], case.input_tokens))

    def checked_pins(revision):
        sources = pins(revision)
        file = bank.P / ordinary.THIS
        require(file.read_bytes() == basis.validation.git('show', f'{revision}:{ordinary.THIS}'),
                'commit the exact ordinary-prefill route reader')
        return dict(sources, **{ordinary.THIS: bank.sha(file)})

    ctx.baseline, ctx.configuration, ctx.routes, ctx.pins = baseline, checked_configuration, checked_route, checked_pins
    return ctx


def quality_workload(name):
    require(name in SCREEN_ORDER, 'select one of the two held-out exact-answer tasks')
    case, proof = workload(name, 1)
    return replace(case, name=f'delayed-top5-{name}'), proof


def delayed_quality(name):
    import dflash2_decode_cpu_top5_delayed as delayed
    import dflash2_decode_cpu_top5_quality as top5
    import dflash2_prefill_dual_aot_continuation as jit

    case, prompt = quality_workload(name)
    protocol = dict(model.PLAN, order=list(QUALITY_ORDER), tasks=list(SCREEN_ORDER),
                    input_tokens=case.input_tokens, wire_sha256=case.wire_sha256, prompt=prompt,
                    scope='Fresh same-build servers compare the same exact-answer reasoning task. '
                          'Only the delayed CPU expert selector differs.',
                    acceptance='Both answers must pass the oracle after normal stop. Reconcile native segments '
                               'and draft counts. Require actual delayed omission in the candidate; a short '
                               'answer that never reaches the switch remains inconclusive for the route.',
                    limits='This task qualifies answer preservation. A different reasoning trace is allowed. '
                           'Throughput, weak-agreement classification and physical context have separate gates.')

    def decide(processes):
        require(tuple(p['arm'] for p in processes) == QUALITY_ORDER
                and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == 2
                and all(p['passed'] and p['complete'] and p['ownership_closed'] and p['native_exit_code'] == 0
                        and not p['fresh_faults'] for p in processes), 'require two independent closed task processes')
        stock, candidate = processes
        top5.matched(stock['evidence']['samples'], candidate['evidence']['samples'])
        outcomes = {}
        for p in processes:
            sample, = p['evidence']['samples']
            observed = p['evidence']['observation']
            outcomes[p['arm']] = dict(answer_correct=observed['answer_correct'], normal_stop=sample['finish_reason'] == 'stop',
                                      generated=observed['native_generated'], drafts_accepted=sample['drafts_accepted'],
                                      drafts_offered=sample['drafts_offered'], omissions=p['routes']['delayed_omissions'])
        exercised = any(segment['emitted_after_cut'] > 0 for segment in outcomes['cpu-top5']['omissions'])
        return dict(outcomes=outcomes, delayed_route_exercised=exercised,
                    answer_preservation_passed=exercised and all(r['answer_correct'] and r['normal_stop'] for r in outcomes.values()),
                    model_speed_qualified=False, adopted=False)

    ctx = model.experiment(case, source=THIS, protocol=protocol, decide=decide)
    native_context = jit.jit_experiment()
    base_config, base_route, base_pins, base_current = ctx.configuration, ctx.routes, ctx.pins, ctx.current
    ctx.ORDER = QUALITY_ORDER
    ctx.budgets = dict(ctx.budgets, wall=3600)

    def baseline():
        base = jit.closed_jit_baseline()
        build = bank.previous.read(delayed.trial.DELAYED_ROOT / 'record.json')
        delayed.trial.delayed_check(build)
        proof = basis.validation.committed(bank.RESULT, (delayed.KEY,))
        identity = bank.signature(delayed.trial.recovery.builder.compact(build))
        require(delayed.trial.recovery.legacy.retained.closed(proof, 'closed') and proof['host']['passed']
                and proof['plan']['native_build_sha256'] == identity and proof['plan']['binary'] == build['binaries']['strata']
                and proof['outcomes']['delayed-long']['route']['omitted_entries'] > 0
                and build['driver'] == base['driver'], 'require the exact admitted delayed verifier')
        return dict(base, binary=build['binaries']['strata'], native_source_commit=build['native_source_commit'],
                    native_build_sha256=identity, delayed_admission_sha256=bank.signature(proof))

    def environment(row, plan):
        env = native_context.environment(row, plan)
        require(delayed.original.FLAG not in env and 'STRATA_TRACE' not in env, 'unexpected inherited verifier selector')
        return dict(env, **{delayed.original.FLAG: 'after-32'}) if plan['arm'] == 'cpu-top5' else env

    def current(row):
        normalized = [{k: v.replace(p['root'], '<case>') for k, v in environment(row, p).items()
                       if k != delayed.original.FLAG} for p in row['plans']]
        require(normalized[0] == normalized[1], 'another native setting differs')
        return base_current(row)

    def routes(log, samples, arm):
        result = base_route(log, samples, 'dflash2')
        jit.jit_profile(log, bank.previous.read(ctx.ROOT / 'record.json')['expert_ranking'])
        require(not delayed.original.OMITTED.search(log), 'unexpected immediate top-five selection')
        sample, = samples
        headers = list(re.finditer(model.footer.HEADER, log, re.M))
        matches = list(QUALITY_MARKER.finditer(log))
        require(len(headers) == len(sample['native_segments']) and not (matches and arm == 'stock'),
                'unexpected native request or stock omission')
        omissions = []
        start = 0
        first_output = delayed.FIRST_STOCK_OUTPUTS
        for i, (header, segment) in enumerate(zip(headers, sample['native_segments'], strict=True)):
            markers = [(int(m[1]), int(m[2])) for m in matches if start <= m.start() < header.start()]
            if markers:
                (cut, omitted), = markers
                require(first_output <= cut < first_output + 4 and cut <= segment['generated'] and omitted > 0,
                        'invalid delayed native cutoff')
                omissions.append(dict(segment=i, start_after_outputs=cut, omitted_entries=omitted,
                                      emitted_after_cut=segment['generated'] - cut))
            elif arm != 'stock':
                require(segment['generated'] < first_output + 4, 'delayed dispatch missing beyond the last eligible cutoff')
            start = header.end()
        require(len(omissions) == len(matches), 'unbound delayed marker')
        return dict(result, delayed_omissions=omissions)

    ctx.baseline, ctx.environment, ctx.routes, ctx.match_samples = baseline, environment, routes, top5.matched
    ctx.current = current
    ctx.configuration = lambda row, plan: base_config(row, dict(plan, arm='dflash2'))
    ctx.command = lambda plan: [*model.command(plan, source=THIS), str(plan['index'])]
    ctx.pins = jit.previous.context.pin_reader(lambda rev: base_pins(rev) | native_context.pins(rev),
                                              (delayed.THIS, delayed.trial.THIS, top5.THIS))
    return ctx


if __name__ == '__main__':
    if sys.argv[1:2] == ['client']:
        root = Path(sys.argv[2])
        quality = re.fullmatch(r'dflash2-delayed-top5-(.+)-model-v1', root.parent.name)
        if quality:
            case, _ = quality_workload(quality[1])
            model.collect(root, int(sys.argv[3]), case=case, index=int(sys.argv[4]))
        else:
            match = re.fullmatch(r'dflash2-weak-(.+)-seed([1-3])-model-v2', root.parent.name)
            require(match is not None and match[1] in CASES, 'unexpected weak workload owner')
            case, _ = workload(match[1], int(match[2]))
            model.collect(root, int(sys.argv[3]), case=case, experiment_root=bank.B / key(match[1], int(match[2])).replace('_', '-'))
    elif sys.argv[1:2] == ['--delayed-quality']:
        name, action = sys.argv[2:]
        sys.argv[:] = [sys.argv[0], action]
        model.clock.main(delayed_quality(name))
    elif sys.argv[1:] == ['count']:
        for name in SCREEN_ORDER:
            case, proof = workload(name, 1)
            print(name, case.input_tokens, case.wire_sha256, proof['rendered_sha256'])
    elif sys.argv[1:] == ['count-settlement']:
        for seed in SEEDS:
            case, proof = workload(SETTLEMENT_CASE, seed)
            print(case.name, case.input_tokens, case.wire_sha256, proof['rendered_sha256'])
    else:
        name, raw_seed, action = sys.argv[1:]
        require(name in CASES and raw_seed in tuple(map(str, SEEDS)), 'select a fixed workload and seed')
        sys.argv[:] = [sys.argv[0], action]
        model.clock.main(experiment(name, int(raw_seed)))
