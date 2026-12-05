"""Check long-context graph transitions before measuring the official workload."""

import fcntl
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import dflash2_decode_kv_compact_long_build as build
import dflash2_decode_kv_compact_phase as phase
import dflash2_decode_kv_compact_speed as speed
import dflash2_decode_kv_compact_trial as trial
from check_dflash2_model import request_ids, wire
from engine_once import native_environment

bank, primary, basis, require = trial.bank, trial.primary, trial.basis, trial.require
validation = basis.validation
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
CHECK = 'dflash2_decode_kv_compact_long_admission_v1'
CHECK_ROOT = bank.B / CHECK.replace('_', '-')
ORDER = ('host', 'scalar', 'compact')
GEOMETRY = ((82, 32), (phase.pilot.INPUT, phase.pilot.OUTPUT), (82, 32))
CHECK_PLAN = dict(requests=[list(item) for item in GEOMETRY], order=list(ORDER),
                  trial='Both orders of graph state in one engine: short, long, short. Require matching '
                        'outputs, draft and expert work; switch only width-four replay above 20,480 cells.',
                  stop='Close on first route, data, ownership or validation failure.')
SPEED = 'dflash2_decode_kv_compact_long_speed_v1'
SPEED_ROOT = bank.B / SPEED.replace('_', '-')
SPEED_ORDER = ('scalar', 'compact', 'compact', 'scalar', 'scalar', 'compact')
REPLAYS = re.compile(r'^strata serve: KV_COMPACT_REPLAYS width4=(\d+)$', re.M)


def native():
    base = trial.reference.closed_jit_baseline()
    info = bank.previous.read(build.ROOT / 'record.json')
    cfg = build.context()
    cfg.check(info)
    require(cfg.legacy.retained.closed(info, 'built') and info['base_binary'] == base['binary']
            and info['base_build_sha256'] == base['native_build_sha256'], 'require the new coherent B570 image')
    return dict(base, binary=info['binaries']['strata'], native_source_commit=info['native_source_commit'],
                native_build_sha256=bank.signature(cfg.builder.compact(info))), info


def environment(context, base, plan):
    env = trial.arm_environment(context, base, plan)
    if plan['arm'] == 'compact':
        env[trial.FLAG] = 'long'
    return env


def replay_routes(text, arm, reads):
    headers = list(re.finditer(primary.footer.HEADER, text, re.M))
    captures = list(trial.CAPTURE.finditer(text))
    scores = trial.suite.score_routes(text, grid=False)
    plain = [trial.kv.KV_PLAN.fullmatch(line[len(trial.kv.PREFIX):]) for line in text.splitlines()
             if line.startswith(trial.kv.PREFIX)]
    require(len(headers) == len(reads)
            and text.count('strata serve: KV_COMPACT_WINDOWS') == text.count('strata serve: KV_COMPACT_REPLAYS') == len(reads)
            and len(captures) == len(scores) == len(plain) == text.count('strata verify KV_COMPACT:'),
            'incomplete request or finalized graph records')
    actual = list(zip(captures, scores, plain, strict=True))
    begin = 0
    counts, selected, graphs = [], [], []
    for i, (header, read) in enumerate(zip(headers, reads, strict=True)):
        require(tuple(map(int, header.groups()[0:3])) == (read, 0, read), 'unexpected reuse or extent')
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        footer = text[header.end():end]
        total, = map(int, trial.WINDOWS.findall(footer))
        used, = map(int, REPLAYS.findall(footer))
        compact = arm == 'compact' and read >= 20481
        require(used == (total if compact else 0), 'wrong actual compact KV replays for this request')
        width4 = 0
        for marker, score, scalar in actual:
            if not begin <= marker.start() < header.start():
                continue
            phase_name, width, armed, calls = marker[1], *map(int, marker.groups()[1:])
            layers = score['reference_calls']
            width4 += int(phase_name == 'decode' and width == 4)
            expected = layers if compact and phase_name == 'decode' and width == 4 else 0
            require(scalar is not None and scalar[1] == phase_name == score['phase']
                    and int(scalar[2]) == width == score['width']
                    and int(arm == 'compact') == armed and calls == expected
                    and tuple(map(int, scalar.groups()[2:])) == (0, layers - expected, 0),
                    'recorded KV graph does not match the request policy')
        counts.append(total)
        selected.append(used)
        graphs.append(width4)
        begin = header.end()
    require(all(marker.start() < headers[-1].start() for marker in captures), 'post-request graph capture')
    return dict(width4_replays=counts, compact_replays=selected, width4_captures=graphs)


def inspect(text, arm, requests):
    ledger = replay_routes(text, arm, [row['read'] for row in requests])
    work = [list(map(int, match)) for match in re.findall(primary.footer.COPY, text, re.M)]
    switched_to_scalar = text.splitlines().count('strata verify KV_COMPACT_SWITCH: tokens=4 old=1 new=0')
    require(len(work) == len(GEOMETRY) and all(len(row) == 8 for row in work)
            and all(count > 0 for count in ledger['width4_replays'])
            and switched_to_scalar == int(arm == 'compact')
            and (arm != 'compact' or ledger['width4_captures'] == [1, 1, 1]),
            'exercise short-to-long and long-to-short width-four transitions')
    return dict(ledger, expert_work=work, switched_to_scalar=switched_to_scalar)


def pins(context, revision):
    return trial.reference.previous.context.pin_reader(
        context.pins, (THIS, build.THIS, phase.THIS, phase.pilot.THIS, trial.THIS, speed.THIS,
                       trial.suite.THIS, *phase.model.SOURCES))(revision)


def check_inputs(revision, *, prompt_reference=None):
    base, engine = native()
    context = trial.reference.jit_experiment()
    files = pins(context, revision)
    config = primary.speed.generation.configuration(base, dict(root=str(CHECK_ROOT), index=0))
    tokenizer = Path(config['tokenizer'])
    short = request_ids(tokenizer)
    require(short['thinking'] and (len(short['ids']), short['generated']) == GEOMETRY[0]
            and short['wire_sha256'] == validation.committed(bank.RESULT, (trial.SHORT,))['wire_sha256'],
            'recover the original short DFlash2 fixture')
    if prompt_reference is None:
        prompt_reference = trial.reference.closed_jit_baseline()
    long, prompt = phase.pilot.prompt(prompt_reference, tokenizer)
    payloads = (wire(short['ids'], short['generated']), long, wire(short['ids'], short['generated']))
    cases, envs = [], []
    for index, arm in enumerate(ORDER):
        root = CHECK_ROOT / arm
        plan = dict(root=str(root), arm=arm, index=index)
        env = environment(context, base, plan)
        binary = engine['binaries'][build.original.POLICY] if arm == 'host' else base['binary']
        command = [binary['path']]
        if arm != 'host':
            env = native_environment(base, env)
            env.update(STRATA_TRACE='1', LD_DEBUG='libs', UR_ENABLE_LAYERS='UR_LAYER_PARAMETER_VALIDATION',
                       UR_LOG_VALIDATION=f'level:warning;flush:warning;output:file,{root / "validation.log"}')
            env.pop('UR_LOG_TRACING', None)
            command += ['--serve', *config['args']]
        cases.append(dict(arm=arm, root=str(root), command=command, binary=binary,
                          environment_sha256=bank.signature(env), limits=phase.pilot.LIMITS))
        envs.append(env)
    return dict(source_commit=revision, source_inputs=dict(files=len(files), sha256=bank.signature(files)),
                plan=CHECK_PLAN, cases=cases, prompt=prompt, short_wire_sha256=short['wire_sha256'],
                limits=phase.pilot.LIMITS, **{k: base[k] for k in ('boot', 'driver', 'binary', 'native_source_commit',
                                                                 'native_build_sha256')}), envs, base, payloads


def save(row):
    bank.stage.write(CHECK_ROOT / 'record.json', row)
    data = bank.previous.read(bank.RESULT)
    data[CHECK] = row
    bank.stage.write(bank.RESULT, data)


def check(action):
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', *ORDER),
            'use the pinned interpreter and one admission stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        if action == 'prepare':
            require(not CHECK_ROOT.exists() and CHECK not in validation.committed(bank.RESULT), 'fresh admission only')
            revision = validation.git('rev-parse', 'HEAD').decode().strip()
            row, _, _, _ = check_inputs(revision)
            for case in row['cases']:
                for subdir in ('tmp', 'cache'):
                    (Path(case['root']) / subdir).mkdir(mode=0o700, parents=True)
            save(dict(row, stage='prepared', outcomes={}, active=False, complete=False,
                      passed=False, ownership_closed=True))
            return
        row = bank.previous.read(CHECK_ROOT / 'record.json')
        frozen, envs, base, payloads = check_inputs(row['source_commit'])
        index = ORDER.index(action)
        require(row == validation.committed(bank.RESULT, (CHECK,)) and all(row[k] == v for k, v in frozen.items())
                and row['stage'] in ('prepared', 'running') and row['ownership_closed'] and not row['active']
                and tuple(row['outcomes']) == ORDER[:index], 'commit the exact preceding admission stage')
        if action == 'host':
            def host_output(stdout, stderr, _out):
                require(stdout.startswith('verify-window-policy: passed ') and not stderr.strip(),
                        'host policy did not pass on the coherent build')
            out = trial.suite.run_case(row['cases'][index], envs[index], None, base, host_output, validate_device=False)
        else:
            out = phase.run(row, envs[index], base, payloads, index, geometry=GEOMETRY, inspect=inspect)
            if action == 'compact' and out['passed'] and not phase.matched_work(row['outcomes']['scalar'], out):
                out.update(passed=False, error='long or short request work differs from the scalar control')
        row['outcomes'][action] = out
        closed = action == ORDER[-1] and out['passed']
        row.update(stage='closed' if closed else 'running' if out['passed'] else 'failed',
                   complete=closed, passed=closed, ownership_closed=out['ownership_closed'])
        save(row)
        require(out['passed'], out.get('error', 'long-context admission failed'))


def baseline():
    base, _ = native()
    row = validation.committed(bank.RESULT, (CHECK,))
    require(row == bank.previous.read(CHECK_ROOT / 'record.json') and row['stage'] == 'closed'
            and row['complete'] and row['passed'] and row['ownership_closed'] and not row['active']
            and all(row[k] == base[k] for k in ('boot', 'driver', 'binary', 'native_source_commit', 'native_build_sha256'))
            and tuple(row['outcomes']) == ORDER
            and all(p['passed'] and p['ownership_closed'] and not p['fresh_faults'] for p in row['outcomes'].values()),
            'finish the exact short-long-short admission')
    return dict(base, compact_long_admission_sha256=bank.signature(row),
                request_identities={trial.WORKLOAD: base['request_identities'][trial.WORKLOAD]})


def experiment():
    ctx = speed.experiment()
    env_context = trial.reference.jit_experiment()
    ctx.KEY, ctx.ROOT, ctx.THIS = SPEED, SPEED_ROOT, THIS
    ctx.ORDER = SPEED_ORDER
    ctx.baseline = baseline
    ctx.environment = lambda base, plan: environment(env_context, base, plan)
    ctx.protocol = dict(trial.SPEED_PLAN, order=list(SPEED_ORDER), phase_evidence=build.PHASE,
                        scope='Three counterbalanced pairs, with four identical official warmups and a '
                              'sustained 96K code request in each process.',
                        decision='Require matched work and a decode win in each pair. Require paired '
                                 'median prefill and client TTFT ratios at most one.',
                        route_policy='All four official warmups use scalar in both arms. Only the long request '
                                     'may use compact width four; audit every actual replay.')
    ctx.pins = lambda revision: pins(env_context, revision)

    def routes(text, samples, arm):
        frozen = bank.previous.read(SPEED_ROOT / 'record.json')
        checked = trial.reference.jit_routes(text, samples, (trial.WORKLOAD,), frozen['expert_ranking'])
        require(len(samples) == 5 and samples[-1].get('workload') == trial.WORKLOAD, 'four official warmups required')
        ledger = replay_routes(text, arm, [s['read_tokens'] for s in samples])
        require(ledger['width4_replays'][-1] > 0
                and (arm != 'compact' or ledger['width4_captures'][-1] == 1),
                'expected the isolated long-request graph')
        checked[trial.WORKLOAD].update(width4_windows=ledger['width4_replays'][-1],
                                       compact_replays=ledger['compact_replays'][-1],
                                       warmup_width4=ledger['width4_replays'][:-1])
        return checked

    def decision(processes):
        require(tuple(p['arm'] for p in processes) == SPEED_ORDER
                and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == 6
                and all(p['passed'] and p['complete'] and p['ownership_closed'] and not p['fresh_faults']
                        for p in processes), 'require the six independent model processes')
        pairs = [(processes[0], processes[1]), (processes[3], processes[2]), (processes[4], processes[5])]
        result = trial.paired.compare_workload(pairs, trial.WORKLOAD)
        warmups = [p['routes'][trial.WORKLOAD]['warmup_width4'] for p in processes]
        same = all(counts == warmups[0] for counts in warmups)
        width4_kept = all(a['routes'][trial.WORKLOAD]['width4_windows'] == b['routes'][trial.WORKLOAD]['width4_windows']
                          for a, b in pairs)
        return dict(result, warmup_width4_preserved=same, width4_work_preserved=width4_kept,
                    eligible_for_qualification=same and width4_kept and result['eligible_for_qualification'])

    ctx.routes, ctx.evidence_reader.decide = routes, decision
    return ctx


if __name__ == '__main__':
    if sys.argv[1:2] == ['--check']:
        check(*sys.argv[2:])
    else:
        primary.clock.main(experiment())
