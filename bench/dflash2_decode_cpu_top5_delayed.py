"""Validate the delayed fixed-five serving boundary and its actual routed work."""

from collections import Counter
import fcntl
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
import dflash2_decode_cpu_top5_admission as original


bank, basis, validation, require = original.bank, original.basis, original.validation, original.require
trial, model, retained, replay = original.trial, original.model, original.retained, original.replay
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_cpu_top5_delayed_admission_v1'
ROOT = bank.B / KEY.replace('_', '-')
FIRST_STOCK_OUTPUTS = 32
CAPS = {'stock': 48, 'delayed-short': 32, 'delayed-long': 48}
ORDER = tuple(CAPS)
DELAY_MARKER = re.compile(r'^strata serve: DFLASH2_CPU_TOP5_DELAYED start_after_outputs=(\d+) omitted_entries=(\d+)$', re.M)
PLAN = dict(order=list(ORDER), caps=CAPS, first_stock_outputs=FIRST_STOCK_OUTPUTS,
    gate='Require the same first 32 output IDs as stock. Check zero activation in a 32-output request and exactly '
         'one activation at the first eligible verifier window in a 48-output request. Reconstruct CPU ranks and '
         'resident contributions from each window. Keep the original prefill and no-copy routes.',
    limits='This is short admission for correctness and fault detection. Sustained speed, answer quality, '
           'prefill preservation at long input and full-context recovery need their own comparisons.')


def plan_inputs(revision):
    native = bank.previous.read(trial.DELAYED_ROOT / 'record.json')
    trial.delayed_check(native)
    require(trial.recovery.legacy.retained.closed(native, 'built'), 'finish the exact coherent delayed build')
    ctx = retained.jit_experiment()
    base = ctx.baseline()
    old = bank.previous.read(trial.MASS_ROOT / 'record.json')
    require(native['base_binary'] == old['binaries']['strata'] and old['base_binary'] == base['binary']
            and native['driver'] == base['driver'], 'the delayed engine no longer shares the measured serving base')
    args = base['validated_dflash2_args']
    for flag, value in (('--pcie-frac', '0'), ('--adapt-swaps', '0'), ('--spec', '4'),
                        ('--draft', 'dflash2'), ('--max-context', '262144')):
        require(args.count(flag) == 1 and args[args.index(flag) + 1] == value, 'unexpected native argument: ' + flag)
    require('--no-spec-split' in args and '--dump-routing' not in args, 'require fixed, unsplit stock placement')
    probe = model.request_ids(Path(base['configuration']['tokenizer']))
    old_short = validation.committed(bank.RESULT, ('dflash2_decode_kv_admission_v1',))
    require(probe['thinking'] and probe['prompt_tokens'] == old_short['read_tokens'] == original.EXPECTED_PROMPT
            and probe['generated'] == old_short['output_cap'] == FIRST_STOCK_OUTPUTS
            and probe['wire_sha256'] == old_short['wire_sha256'], 'the original thinking prompt changed')
    pins = ctx.pins(revision)
    extra = (THIS, original.THIS, trial.THIS, *model.SOURCES,
             *(Path(m.__file__).resolve().relative_to(bank.P).as_posix()
               for m in (replay, model.owner_module, model.restore, validation)))
    for name in extra:
        file = bank.P / name
        require(file.read_bytes() == validation.git('show', revision + ':' + name), 'changed admission input: ' + name)
        pins[name] = bank.sha(file)
    binary = native['binaries']['strata']
    host = native['binaries'][trial.TOP5.host_target]
    host_env = dict(native['recipe']['environment'], TMPDIR=str(ROOT / 'host' / 'tmp'),
                    XDG_CACHE_HOME=str(ROOT / 'host' / 'cache'))
    cases, envs = {}, {}
    for index, arm in enumerate(ORDER):
        root = ROOT / arm
        env = original.native_environment(base, ctx.environment(base, dict(root=str(root), index=index, arm=arm)))
        require(original.FLAG not in env and 'STRATA_TRACE' not in env
                and env.get('STRATA_CPU_WORK_CENSUS', '0') == '0', 'unexpected inherited observer or selector')
        env.update(STRATA_TRACE='1', LD_DEBUG='libs', UR_ENABLE_LAYERS='UR_LAYER_PARAMETER_VALIDATION',
                   UR_LOG_VALIDATION=f'level:warning;flush:warning;output:file,{root / "validation.log"}')
        env.pop('UR_LOG_TRACING', None)
        if arm != 'stock':
            env[original.FLAG] = 'after-32'
        envs[arm] = env
        cases[arm] = dict(command=[binary['path'], '--serve', *args, '--dump-routing', str(root / original.TRACE)],
                          root=str(root), cap=CAPS[arm], environment_sha256=bank.signature(env),
                          wire_sha256=sha256(model.wire(probe['ids'], CAPS[arm])).hexdigest())
    normalized = [{k: v.replace(cases[arm]['root'], '<case>') for k, v in env.items() if k != original.FLAG}
                  for arm, env in envs.items()]
    require(all(env == normalized[0] for env in normalized), 'another environment setting changed')
    return dict(source_commit=revision, source_inputs=pins, native_build_sha256=bank.signature(trial.recovery.builder.compact(native)),
                native_source_commit=native['native_source_commit'], binary=binary, boot=base['boot'], driver=base['driver'],
                profile=base['expert_ranking'], profile_sha256=base['expert_ranking_sha256'], model_sha256=bank.signature(base['model_assets']),
                runtime_manifest=base['runtime_manifest'], draft_assets=base['dflash2_assets'],
                host_binary=host, host_environment_sha256=bank.signature(host_env), request=probe, cases=cases,
                protocol=PLAN, limits=original.LIMITS), envs, base


def count_route(log, data, profile, request, arm):
    (header,) = list(re.finditer(original.footer.HEADER, log, re.M))
    (copy,) = list(re.finditer(original.footer.COPY, log, re.M))
    prompt = original.EXPECTED_PROMPT
    require(header.end() < copy.start() and tuple(map(int, header.groups())) == (
        prompt, 0, prompt, CAPS[arm], request['accepted'], request['offered']), 'native footer differs from the wire result')
    before = log[:header.start()]
    require(before.count('strata prefill policy: requested=throughput route=cache-window') == 1
            and before.count('strata DFlash2: eager, ') == 1 and not original.OMITTED.search(before),
            'unexpected short prefill, drafter, or immediate omission route')
    counts = dict(zip(original.footer.COPY_KEYS, map(int, copy.groups()), strict=True))
    require(all(counts[k] == 0 for k in original.footer.COPY_KEYS[:6]), 'unexpected PCIe expert work')
    windows = [tuple(map(int, values)) for values in original.WINDOW.findall(before)]
    widths = [width for _, width in windows]
    require(len(windows) > 1 and windows[0] == (prompt - 1, 1)
            and all(1 <= width <= 4 and 0 <= pos <= 262144 - width for pos, width in windows)
            and all(1 <= following - pos <= width for (pos, width), (following, _) in zip(windows, windows[1:]))
            and sum(widths) - len(windows) == request['offered'], 'invalid verifier window extent')
    first_cut = next((pos - windows[0][0] for pos, _ in windows if pos - windows[0][0] >= FIRST_STOCK_OUTPUTS), None)
    if arm != 'delayed-long':
        first_cut = None
    else:
        require(first_cut is not None, 'the long diagnostic never reaches the delayed cutoff')
    markers = [tuple(map(int, values)) for values in DELAY_MARKER.findall(before)]
    stock = replay.expected_membership(profile)
    jobs, entries, tail, resident = 0, 0, 0, 0
    for (pos, _), frame in zip(windows, replay.window_routes(data, widths), strict=True):
        active = first_cut is not None and pos - windows[0][0] >= first_cut
        for rows, membership in zip(frame, stock, strict=True):
            kept = Counter()
            for row in rows:
                for rank, expert in enumerate(row):
                    if (membership >> expert) & 1:
                        resident += 1
                    elif active and rank >= 5:
                        tail += 1
                    else:
                        kept[expert] += 1
            jobs += len(kept)
            entries += sum(kept.values())
    require((jobs, entries) == (counts['cpu_unique_misses'], counts['cpu_entries'])
            and resident + entries + tail == sum(widths) * 48 * 10
            and (markers == [(first_cut, tail)] and tail > 0 if first_cut is not None else not markers and tail == 0),
            'CPU jobs or delayed cutoff differ from the captured ranks')
    return dict(first_cut=first_cut, expert_work=counts, omitted_entries=tail, resident_entries=resident,
                windows=len(windows), verifier_rows=sum(widths), route_sha256=sha256(data).hexdigest())


def run(row, arm, env, base):
    plan = row['plan']
    case = plan['cases'][arm]
    root = Path(case['root'])
    require(not (root / 'execution.json').exists() and bank.sha(plan['binary']['path']) == plan['binary']['sha256'],
            'require a fresh owned case and the exact delayed executable')
    cursor, = [line.removeprefix('-- cursor: ') for line in subprocess.check_output(
        ['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'], text=True, timeout=15).splitlines()
        if line.startswith('-- cursor: ')]
    owners = model.owner_module
    owner = owners.Owner(root / 'owned', lambda: bank.stage.write(root / 'execution.json',
        dict(active=bool(owner.active), commands=owner.commands)))
    result = dict(arm=arm, complete=False, host_probe_accepted=False)

    def exchange(io, _entry):
        info = {}
        while (line := io.line(600)).startswith('INFO '):
            info.update(field.split('=', 1) for field in line.split()[1:])
        require(line == 'READY 262144 stop' and all(info.get(k) == v for k, v in model.INFO.items()),
                'unexpected native context, KV pool or verifier setup')
        wire = model.wire(plan['request']['ids'], case['cap'])
        require(sha256(wire).hexdigest() == case['wire_sha256'], 'wire identity differs')
        io.send(wire)
        parser = model.RequestProtocol(original.EXPECTED_PROMPT, case['cap'])
        while parser.done is None:
            parser.feed(io.line(90))
        result['request'] = dict(prefix_sha256=bank.signature(parser.tokens[:FIRST_STOCK_OUTPUTS]),
            output_sha256=bank.signature(parser.tokens), generated=len(parser.tokens),
            accepted=int(parser.done[6]), offered=int(parser.done[7]))
        io.send(b'QUIT\n')
        io.exit(90)

    try:
        entry, _, err = owner.run(arm, case['command'], env, bank.P, interaction=exchange, **plan['limits'])
        result['native_exit_code'] = entry['exit_code']
        result['native_identity'] = {k: entry['direct_identity'][k] for k in ('pid', 'start_ticks', 'sid')}
        require(owners.closed(entry) and entry['exit_code'] == 0, 'native process or teardown failed')
        log = err.read_text()
        proof = validation.preload_evidence(log, entry['pid'])
        warning = root / 'validation.log'
        require(proof['loader'] == base['native_validation_probe']['loader']['path']
                and (not warning.exists() or warning.stat().st_size == 0)
                and not re.search(r'(?m)^strata mtp: .*loaded|UR_RESULT_ERROR_|ZE_RESULT_ERROR_|teardown uncertain', log),
                'unexpected MTP or runtime validation')
        retained.jit_profile(log, plan['profile'])
        trace = root / original.TRACE
        require(0 < trace.stat().st_size <= plan['limits']['file_cap'], 'missing or oversized short route trace')
        result['route'] = count_route(log, trace.read_bytes(), plan['profile'], result['request'], arm)
        if arm != 'stock':
            stock = row['outcomes']['stock']
            require(result['native_identity'] != stock['native_identity']
                    and result['request']['prefix_sha256'] == stock['request']['prefix_sha256'],
                    'the delayed mode changed the first 32 outputs')
        result['providers'] = bank.device.loaded_providers(log, dict(environment=env,
            native_validation_probe=base['native_validation_probe'], runtime_manifest=base['runtime_manifest']))
        require(all(bank.sha(p) == h for p, h in plan['draft_assets'].items()), 'drafter asset differs')
        basis.comparison.shared.models.model_pins(base['configuration'], base['model_assets'], full=False)
        result.update(complete=True, host_probe_accepted=True)
    except BaseException as error:
        result['error'] = repr(error)
    finally:
        validation.finish(result, owner, cursor, plan['boot'])
        result['passed'] &= result.get('driver_after') == plan['driver']
        row['outcomes'][arm] = result
        done = result['passed'] and arm == ORDER[-1]
        row.update(stage='closed' if done else 'partial' if result['passed'] else 'failed',
                   passed=done, complete=done, active=bool(owner.active), ownership_closed=result['ownership_closed'])
        original.save(row, root=ROOT, key=KEY)
    print({k: result.get(k) for k in ('arm', 'passed', 'fresh_faults', 'error')}, flush=True)
    require(result['passed'], result.get('error') or 'delayed short admission failed')


def host(row):
    plan = row['plan']
    binary = plan['host_binary']
    native = bank.previous.read(trial.DELAYED_ROOT / 'record.json')
    root = ROOT / 'host'
    env = dict(native['recipe']['environment'], TMPDIR=str(root / 'tmp'), XDG_CACHE_HOME=str(root / 'cache'))
    require(row['stage'] == 'prepared' and 'host' not in row and bank.signature(env) == plan['host_environment_sha256']
            and bank.sha(binary['path']) == binary['sha256'], 'require the pinned same-build bounds fixture')
    owners = model.owner_module
    owner = owners.Owner(root / 'owned', lambda: bank.stage.write(root / 'execution.json', owner.commands))
    outcome = dict(passed=False)
    try:
        entry, out, err = owner.run('expert-dispatch-bounds', [binary['path']], env, trial.DELAYED_ROOT / 'source',
                                    **original.HOST_LIMITS)
        outcome['native_exit_code'] = entry['exit_code']
        require(owners.closed(entry) and entry['exit_code'] == 0 and not err.read_bytes()
                and out.read_text().startswith(trial.TOP5.host_success + 'expert-dispatch-bounds: passed weighted CPU tail cases=5\n'),
                'same-build expert dispatch bounds did not pass')
        outcome.update(passed=True, stdout_sha256=bank.sha(out))
    except BaseException as error:
        outcome['error'] = repr(error)
    finally:
        row['host'] = outcome
        row['ownership_closed'] = owner.active is None and all(owners.closed(e) for e in owner.commands)
        original.save(row, root=ROOT, key=KEY)
    print(outcome, flush=True)
    require(outcome['passed'] and row['ownership_closed'], outcome.get('error') or 'host fixture did not close')


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', 'host', *ORDER),
            'use the pinned Python and a delayed admission stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        if action == 'prepare':
            require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'inspect the existing delayed admission')
            plan, _, _ = plan_inputs(validation.git('rev-parse', 'HEAD').decode().strip())
            for case in plan['cases'].values():
                for sub in ('tmp', 'cache'):
                    (Path(case['root']) / sub).mkdir(parents=True, mode=0o700)
            for sub in ('tmp', 'cache'):
                (ROOT / 'host' / sub).mkdir(parents=True, mode=0o700)
            original.save(dict(plan=plan, stage='prepared', outcomes={}, active=False, ownership_closed=True,
                               passed=False, complete=False, model_speed_qualified=False), root=ROOT, key=KEY)
        else:
            row = bank.previous.read(ROOT / 'record.json')
            require(row == validation.committed(bank.RESULT, (KEY,)) and not row['active'] and row['ownership_closed']
                    and row['stage'] in ('prepared', 'partial')
                    and all(outcome['passed'] for outcome in row['outcomes'].values()), 'commit the previous successful stage')
            plan, envs, base = plan_inputs(row['plan']['source_commit'])
            require(plan == row['plan'], 'a frozen delayed admission input changed')
            if action == 'host':
                host(row)
            else:
                require(row.get('host', {}).get('passed') and tuple(row['outcomes']) == ORDER[:ORDER.index(action)],
                        'commit the host fixture and each preceding native case')
                run(row, action, envs[action], base)
