"""Screen exact thinking workloads for weak draft agreement at confidence 0.6."""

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


if __name__ == '__main__':
    if sys.argv[1:2] == ['client']:
        root = Path(sys.argv[2])
        match = re.fullmatch(r'dflash2-weak-(.+)-seed([1-3])-model-v2', root.parent.name)
        require(match is not None and match[1] in CASES, 'unexpected weak workload owner')
        case, _ = workload(match[1], int(match[2]))
        model.collect(root, int(sys.argv[3]), case=case, experiment_root=bank.B / key(match[1], int(match[2])).replace('_', '-'))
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
