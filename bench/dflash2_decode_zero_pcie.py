"""Qualify the effect of separating the unused PCIe expert graph."""

import fcntl
from hashlib import sha256
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_decode_qsa_grid_admission as short
import dflash2_decode_qsa_query_pack_speed as comparison


primary, bank, basis, require = comparison.primary, comparison.bank, comparison.basis, comparison.require
validation, retained = basis.validation, primary.retained
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
SHORT_KEY = 'dflash2_decode_zero_pcie_admission_v1'
SPEED_KEY = 'dflash2_decode_zero_pcie_speed_v1'
SHORT_ROOT, SPEED_ROOT = (bank.B / key.replace('_', '-') for key in (SHORT_KEY, SPEED_KEY))
ARMS = ('stock', 'dma', 'inline', 'separate')
ORDER = (*ARMS, *reversed(ARMS))
SELECTORS = ('STRATA_SYCL_VERIFY_ARENA_COPY', 'STRATA_SYCL_VERIFY_PCIE_EARLY',
             'STRATA_SYCL_VERIFY_PCIE_EARLY_AUDIT')
ENABLED = 'strata verify: early PCIe expert graph enabled mode=0 audit=0'
EARLY = re.compile(r'^strata serve: SYCL_PCIE_EARLY launches=(\d+) groups=(\d+) '
                   r'ready_at_pool_return=(\d+) pending_at_pool_return=(\d+)$', re.M)
WORKLOAD = comparison.WORKLOAD
PLAN = dict(order=list(ORDER), workload=WORKLOAD, read=comparison.READ,
            request_sha256=comparison.BODY, selectors={arm: values for arm, values in zip(
                ARMS, (('0', '0', '0'), ('0', '0', '0'), ('1', '0', '0'), ('1', '1', '0')), strict=True)},
            pcie_modes={arm: 'auto' if arm == 'stock' else 'dma' for arm in ARMS},
            scope='One retained native image and the same 96K thinking-enabled code request. '
                  'Isolate DMA mode, the Arena source selector and graph separation in two opposite-order blocks.',
            admission='Require four closed traced short native requests with equal tokens and drafts. '
                      'Verify the executed graph setting and zero staged groups in every request.',
            decision='Keep separate decisions for the three changes and their combination. Advance only on '
                     'repeated decode gain with matched work and preserved output, prefill and client TTFT. '
                     'A later phase-specific production selection must also pass agent, prose, context and RESTORE.',
            stop='Stop on a missing route, unexpected copy, validation, ownership or workload failure.')


def select(environment, arm):
    require(all(environment.get(key, '0') == '0' for key in SELECTORS),
            'this comparison starts from the zero-PCIe stock selectors')
    if arm == 'separate':
        require(environment.get('STRATA_SYCL_VERIFY_OVERLAP', '1') != '0'
                and environment.get('STRATA_SYCL_DECODE_T4_SCHEDULE', 'stock') == 'stock',
                'separate PCIe graphs require stock scheduling with shared/resident overlap')
    return dict(environment, **dict(zip(SELECTORS, PLAN['selectors'][arm], strict=True)))


def configure(configuration, arm):
    args = configuration['args']
    require('--pcie-mode' not in args and args.count('--pcie-frac') == 1
            and args[args.index('--pcie-frac') + 1] == '0', 'require the pinned no-staged-expert configuration')
    mode = PLAN['pcie_modes'][arm]
    return dict(configuration, args=[*args, '--pcie-mode', mode])


def zero_copies(text, arm, expected_requests):
    headers = list(re.finditer(primary.footer.HEADER, text, re.M))
    rows = list(re.finditer(primary.footer.COPY, text, re.M))
    routed = list(EARLY.finditer(text))
    separate = arm == 'separate'
    require(expected_requests == len(headers) == len(rows) == text.count('strata serve: SYCL_EXPERT_COPY ') > 0
            and text.count('early PCIe expert graph enabled') == text.count(ENABLED) == int(separate)
            and len(routed) == text.count('strata serve: SYCL_PCIE_EARLY ') == (len(rows) if separate else 0),
            'missing, malformed or unexpected PCIe route evidence')
    for i, (header, copy) in enumerate(zip(headers, rows, strict=True)):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        require(header.end() <= copy.start() < end and all(int(n) == 0 for n in copy.groups()[:6]),
                'the request submitted PCIe expert groups or its footer is out of order')
        if separate:
            require(copy.end() <= routed[i].start() < end and all(int(n) == 0 for n in routed[i].groups()),
                    'expected a separate graph with no replay for this request')
    return dict(separate_graph=separate, zero_staged_requests=len(rows))


def sources(revision, parent):
    result = parent(revision)
    for name in (THIS, short.THIS, comparison.THIS, comparison.admission.THIS, comparison.admission.build.THIS,
                 'tools/sycl/check_dflash2_model.py', 'tools/sycl/engine_once.py',
                 'tools/sycl/native_request_protocol.py', 'tools/sycl/ur_validation.py'):
        require((bank.P / name).read_bytes() == validation.git('show', f'{revision}:{name}'),
                'commit the exact zero-PCIe comparison input: ' + name)
        result[name] = bank.sha(bank.P / name)
    return result


def short_inputs(revision):
    baseline = retained.baseline()
    pins = sources(revision, primary.experiment().pins)
    cfg = primary.speed.generation.configuration(baseline, dict(root=str(SHORT_ROOT), index=0))
    prompt = short.request_ids(Path(cfg['tokenizer']))
    ids, cap = prompt['ids'], 32
    digest = sha256(short.wire(ids, cap)).hexdigest()
    require(len(ids) == prompt['prompt_tokens'] == 82 and digest == prompt['wire_sha256']
            and prompt['generated'] == cap, 'the short native admission request changed')
    cases, environments = [], {}
    for index, arm in enumerate(ARMS):
        root = SHORT_ROOT / arm
        device = primary.speed.generation.model
        env = select(short.native_environment(baseline, primary.curve.environment(
            baseline, dict(root=str(root), index=index))), arm)
        env.update(STRATA_TRACE='1', LD_DEBUG='libs', UR_ENABLE_LAYERS='UR_LAYER_PARAMETER_VALIDATION',
                   UR_LOG_VALIDATION=f'level:warning;flush:warning;output:file,{root / "validation.log"}')
        env.pop('UR_LOG_TRACING', None)
        environments[arm] = env
        binary = baseline['binary']
        args = configure(cfg, arm)['args']
        cases.append(dict(arm=arm, root=str(root), binary=binary, command=[binary['path'], '--serve', *args],
                          environment_sha256=bank.signature(env), limits=device.LIMITS))
    identity = {k: baseline[k] for k in ('binary', 'native_source_commit', 'native_build_sha256', 'boot', 'driver')}
    fields = dict(identity, source_commit=revision, sources_sha256=bank.signature(pins), plan=PLAN,
                  cases=cases, short_order=list(ARMS), read_tokens=len(ids), output_cap=cap, wire_sha256=digest)
    return fields, environments, (ids, cap), baseline


def save_short(row):
    bank.stage.write(SHORT_ROOT / 'record.json', row)
    entries = bank.previous.read(bank.RESULT)
    entries[SHORT_KEY] = row
    bank.stage.write(bank.RESULT, entries)


def run_short(action):
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', *ARMS),
            'select a short admission stage in the pinned interpreter')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        if action == 'prepare':
            require(not SHORT_ROOT.exists() and SHORT_KEY not in validation.committed(bank.RESULT), 'one new short cohort')
            revision = validation.git('rev-parse', 'HEAD').decode().strip()
            fields, _, _, _ = short_inputs(revision)
            for case in fields['cases']:
                for basename in ('tmp', 'cache'):
                    (Path(case['root']) / basename).mkdir(mode=0o700, parents=True)
            save_short(dict(fields, stage='prepared', outcomes={}, passed=False, complete=False,
                            ownership_closed=True, active=False))
            return
        row = bank.previous.read(SHORT_ROOT / 'record.json')
        fields, env, request, baseline = short_inputs(row['source_commit'])
        require(row == validation.committed(bank.RESULT, (SHORT_KEY,))
                and all(row[k] == v for k, v in fields.items()) and row['ownership_closed'] and not row['active']
                and row['stage'] in ('prepared', 'running') and tuple(row['outcomes']) == ARMS[:ARMS.index(action)],
                'commit the unchanged preceding short stage before launch')

        def inspect(_stdout, text, outcome):
            primary.continuation.standard.profiles.check_profile_startup(text, 'original')
            outcome['zero_pcie'] = zero_copies(text, action, 1)
            if action != ARMS[0]:
                require(outcome['request'] == row['outcomes'][ARMS[0]]['request'],
                        'short native output IDs or draft counts changed')

        case = row['cases'][ARMS.index(action)]
        outcome = short.run_case(case, env[action], request, baseline, inspect, validate_device=True)
        row['outcomes'][action] = outcome
        complete = outcome['passed'] and action == ARMS[-1]
        row.update(stage='closed' if complete else 'running' if outcome['passed'] else 'failed',
                   passed=complete, complete=complete, ownership_closed=outcome['ownership_closed'])
        save_short(row)
        require(outcome['passed'], outcome.get('error', 'zero-PCIe short admission failed'))


def speed_baseline():
    baseline = retained.baseline()
    proof = validation.committed(bank.RESULT, (SHORT_KEY,))
    require(retained.closed(proof, 'closed') and proof == bank.previous.read(SHORT_ROOT / 'record.json')
            and proof['plan'] == PLAN and tuple(proof['outcomes']) == ARMS
            and all(proof[key] == baseline[key]
                    for key in ('binary', 'native_source_commit', 'native_build_sha256', 'boot', 'driver'))
            and all(passed['passed'] and passed['ownership_closed'] and passed['native_exit_code'] == 0
                    and not passed['fresh_faults'] and passed['zero_pcie']['zero_staged_requests'] == 1
                    for passed in proof['outcomes'].values()),
            'require all four bound short routes before the clean comparison')
    return dict(baseline, admission_sha256=bank.signature(proof))


def speed_decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(ORDER)
            and all(p['passed'] and p['complete'] and p['ownership_closed'] and p['native_exit_code'] == 0
                    and not p['fresh_faults'] for p in processes), 'require both complete independent blocks')
    results = {}
    last = len(ORDER) - 1
    for base, candidate in ((0, 1), (1, 2), (2, 3), (0, 3)):
        pairs = [(processes[base], processes[candidate]), (processes[last - base], processes[last - candidate])]
        results[f'{ARMS[base]}_to_{ARMS[candidate]}'] = comparison.compare_workload(pairs, WORKLOAD)
    return dict(comparisons=results, adopted=False)


def speed_experiment():
    ctx = primary.experiment()
    inherited_environment, inherited_current, inherited_pins = ctx.environment, ctx.current, ctx.pins
    inherited_configuration = ctx.configuration
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = SPEED_ROOT, SPEED_KEY, THIS, ORDER
    ctx.baseline, ctx.protocol = speed_baseline, PLAN
    ctx.command = lambda plan: [*primary.continuation.command(plan), '--long-generation-workload', WORKLOAD]
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = comparison.read_subset, speed_decision

    def routes(text, samples, arm):
        result = primary.routes(text, samples, 'dflash2', workloads=(WORKLOAD,))
        return dict(result, zero_pcie=zero_copies(text, arm, len(samples)))

    def environment(row, plan):
        return select(inherited_environment(row, plan), plan['arm'])

    def configuration(row, plan):
        return configure(inherited_configuration(row, plan), plan['arm'])

    def current(row):
        cases = [{key: value.replace(plan['root'], '<process>')
                  for key, value in environment(row, plan).items() if key not in SELECTORS} for plan in row['plans']]
        require(all(env == cases[0] for env in cases), 'another native setting changes between arms')
        return inherited_current(row)

    ctx.routes, ctx.environment, ctx.current, ctx.configuration = routes, environment, current, configuration
    ctx.pins = lambda revision: sources(revision, inherited_pins)
    return ctx


if __name__ == '__main__':
    stage = sys.argv.pop(1)
    require(stage in ('short', 'speed'), 'select bounded short admission or the clean speed comparison')
    if stage == 'short':
        run_short(*sys.argv[1:])
    else:
        primary.clock.main(speed_experiment())
