"""Validate DFlash2 CPU tail omission on a bounded, counted native request."""

from collections import Counter
import fcntl
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
import dflash2_decode_cpu_top5_build as trial
import dflash2_decode_cpu_tail_mass_build as mass_trial
import dflash2_decode_residency_replay as replay
import dflash2_prefill_dual_aot_continuation as retained
import dflash2_prefill_rank_build as build
import dflash2_v2_model as model
from engine_once import native_environment


bank, basis, require = retained.bank, retained.basis, retained.require
validation, footer = basis.validation, retained.primary.footer
KEY = 'dflash2_decode_cpu_top5_admission_v1'
ROOT = bank.B / KEY.replace('_', '-')
HOST_KEY = 'dflash2_decode_cpu_top5_host_v2'
HOST_ROOT = bank.B / HOST_KEY.replace('_', '-')
BUILT = 'c8e51096d'
FIRST_HOST = '94f80c068'
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORDER = ('stock', 'cpu-top5')
MASS_KEY = 'dflash2_decode_cpu_tail_mass_admission_v1'
MASS_ROOT = bank.B / MASS_KEY.replace('_', '-')
MASS_SELECTORS = {'stock': None, 'mass-zero': 'mass=0', 'cpu-top5': '1', 'mass-one': 'mass=1'}
MASS_ORDER = tuple(MASS_SELECTORS)
FLAG = 'STRATA_SYCL_DFLASH2_CPU_TOP5'
TRACE = 'expert-routing.dat'
LIMITS = dict(model.LIMITS, wall=720, cpu=1800)
HOST_LIMITS = dict(wall=30, cpu=30, rss_cap=1 << 30, text_cap=256 << 10,
                   file_cap=1 << 20, total_cap=512 << 10)
EXPECTED_PROMPT = 82
OUTPUT = 32
WINDOW = re.compile(r'^strata trace: window (\d+) (\d+)$', re.M)
OMITTED = re.compile(r'^strata serve: DFLASH2_CPU_TOP5 omitted_entries=(\d+)$', re.M)
MASS_OMITTED = re.compile(r'^strata serve: DFLASH2_CPU_TAIL_MASS fraction=([01]) omitted_entries=(\d+)$', re.M)
PLAN = dict(order=list(ORDER), input_tokens=EXPECTED_PROMPT, output_tokens=OUTPUT,
    scope='Same native binary and short thinking prompt in each fresh process. Change only the CPU tail selector.',
    gate='Require a matching first emitted token and first ranked verifier window. Reconcile every actual CPU '
         'entry, grouped job and omitted tail entry against the captured ranks and fixed stock membership. '
         'Keep all 10 ranks in the anchor. Check no expert copies, quiet validation and closed ownership.',
    decision='Require exact dispatch, valid bounded output and no fresh fault. Record drafts and output hashes '
             'for each arm. Assess sustained speed, task quality and near-capacity behavior in separate runs.')
MASS_PLAN = dict(PLAN, order=list(MASS_ORDER),
    scope='Check zero and full CPU tail weight budgets in separate launches on the same traced native image.',
    gate='Reconcile every CPU job, routed entry and resident contribution with the captured ranks. Require mass zero '
         'to reproduce stock and mass one to reproduce fixed rank in output, route and draft work.',
    decision='Qualify the weight handoff and endpoint selection. Positive intermediate budgets need task, long speed, '
             'context and RESTORE checks on their own workloads.')


def checked_native():
    native = bank.previous.read(trial.TOP5.root / 'record.json')
    build.check(native, variant=trial.TOP5)
    saved = bank.builder.compact(native)
    require(saved == bank.previous.historic(FIRST_HOST, trial.TOP5.key), 'preserve the first host attempt')
    recovered = dict(saved, ownership_closed=True)
    refusal = recovered.pop(trial.TOP5.host_label)
    host = native['commands'][-1]
    require(recovered == bank.previous.historic(BUILT, trial.TOP5.key)
            and recovered['stage'] == 'built' and recovered['passed'] and recovered['complete']
            and not refusal['passed'] and host['error'] == "RuntimeError('artifact cap')"
            and host['session_empty'] and host['direct_child_reaped'] and not host['survivors'],
            'require the original coherent build and closed artifact-budget refusal')
    return native, bank.signature(saved)


def host_plan(revision, native, identity):
    binary = native['binaries'][trial.TOP5.host_target]
    env = dict(native['recipe']['environment'], TMPDIR=str(HOST_ROOT / 'tmp'), XDG_CACHE_HOME=str(HOST_ROOT / 'cache'))
    owner_file = Path(model.owner_module.__file__).resolve().relative_to(bank.P).as_posix()
    sources = {}
    for name in (THIS, owner_file):
        path = bank.P / name
        require(path.read_bytes() == validation.git('show', revision + ':' + name), 'commit the host probe input: ' + name)
        sources[name] = bank.sha(path)
    plan = dict(source_commit=revision, sources=sources, native_build_sha256=identity,
                native_source_commit=native['native_source_commit'], binary=binary, limits=HOST_LIMITS,
                environment_sha256=bank.signature(env), original_attempt=FIRST_HOST,
                reason='Use the same fixture and budget with a private host output directory.')
    return plan, env


def host_stage(action):
    result = bank.RESULT
    native, identity = checked_native()
    if action == 'prepare-host':
        require(not HOST_ROOT.exists() and HOST_KEY not in validation.committed(result), 'fresh host probe required')
        plan, _ = host_plan(validation.git('rev-parse', 'HEAD').decode().strip(), native, identity)
        for sub in ('tmp', 'cache'):
            (HOST_ROOT / sub).mkdir(parents=True, mode=0o700)
        save(dict(plan=plan, stage='prepared', passed=False), root=HOST_ROOT, key=HOST_KEY)
        return
    row = bank.previous.read(HOST_ROOT / 'record.json')
    plan, env = host_plan(row['plan']['source_commit'], native, identity)
    require(row == validation.committed(result, (HOST_KEY,)) and row['stage'] == 'prepared'
            and plan == row['plan'] and not (HOST_ROOT / 'execution.json').exists(), 'check the committed host plan')
    owners = model.owner_module
    owner = owners.Owner(HOST_ROOT / 'owned', lambda: bank.stage.write(HOST_ROOT / 'execution.json', owner.commands))
    try:
        binary = plan['binary']
        entry, out, err = owner.run('cpu-top5-host', [binary['path']], env, trial.TOP5.tree, **plan['limits'])
        row['native_exit_code'] = entry.get('exit_code')
        row['owner_error'] = entry.get('error')
        require(owners.closed(entry) and entry['exit_code'] == 0 and not err.read_bytes()
                and out.read_text() == trial.TOP5.host_success and bank.sha(binary['path']) == binary['sha256'],
                'isolated CPU top-five host fixture failed')
        row.update(stage='closed', passed=True, stdout_sha256=bank.sha(out))
    except BaseException as error:
        row.update(stage='failed', error=repr(error))
    finally:
        row['ownership_closed'] = owner.active is None and all(owners.closed(e) for e in owner.commands)
        save(row, root=HOST_ROOT, key=HOST_KEY)
    print({k: row.get(k) for k in ('passed', 'native_exit_code', 'owner_error', 'error')}, flush=True)
    require(row['passed'] and row['ownership_closed'], row.get('error') or 'host probe is incomplete')


def checked_weighted_native():
    variant = mass_trial.MASS
    native = bank.previous.read(variant.root / 'record.json')
    build.check(native, variant=variant)
    host = native[variant.host_label]
    command = native['commands'][-1]
    require(host['passed'] and host['exit_code'] == 0
            and host['binary'] == native['binaries'][variant.host_target]
            and command['label'] == variant.host_label.replace('_', '-')
            and bank.builder.ownership.closed(command) and command['exit_code'] == 0,
            'require the exact weighted-tail host bounds check')
    return native, bank.signature(bank.builder.compact(native)), host


def inputs(revision, weighted=False):
    ctx = retained.jit_experiment()
    base = ctx.baseline()
    if weighted:
        native, identity, host = checked_weighted_native()
    else:
        native, identity = checked_native()
        host = validation.committed(bank.RESULT, (HOST_KEY,))
        host_receipt, _ = host_plan(host['plan']['source_commit'], native, identity)
        require(host.get('passed') and host['stage'] == 'closed' and host['ownership_closed']
                and host['native_exit_code'] == 0 and host['plan'] == host_receipt
                and host['plan']['native_build_sha256'] == identity, 'require the CPU top-five host bounds check')
    require(native['base_binary'] == base['binary'] and native['base_build_sha256'] == base['native_build_sha256'],
            'require the coherent candidate and its exact host bounds fixture')
    binary = native['binaries']['strata']
    args = base['validated_dflash2_args']
    for flag, value in (('--pcie-frac', '0'), ('--adapt-swaps', '0'), ('--spec', '4'),
                        ('--draft', 'dflash2'), ('--max-context', '262144')):
        require(args.count(flag) == 1 and args[args.index(flag) + 1] == value, 'unexpected native argument: ' + flag)
    require('--no-spec-split' in args and '--dump-routing' not in args, 'require fixed unsplit stock placement')
    probe = model.request_ids(Path(base['configuration']['tokenizer']))
    short = validation.committed(bank.RESULT, ('dflash2_decode_kv_admission_v1',))
    require(probe['thinking'] and probe['prompt_tokens'] == short['read_tokens'] == EXPECTED_PROMPT
            and probe['generated'] == short['output_cap'] == OUTPUT and probe['wire_sha256'] == short['wire_sha256']
            == sha256(model.wire(probe['ids'], OUTPUT)).hexdigest(), 'require the original short thinking prompt')
    pins = ctx.pins(revision)
    extra = (THIS, trial.THIS, build.THIS, *model.SOURCES,
             *(Path(m.__file__).resolve().relative_to(bank.P).as_posix()
               for m in (replay, model.owner_module, model.restore, validation)),
             'tools/sycl/cpu_work_census.py', 'tools/sycl/measurement_guards.py')
    if weighted:
        extra += (mass_trial.THIS,)
    for name in extra:
        f = bank.P / name
        require(f.read_bytes() == validation.git('show', revision + ':' + name), 'changed admission input: ' + name)
        pins[name] = bank.sha(f)
    plans, environments = {}, {}
    selectors = MASS_SELECTORS if weighted else {'stock': None, 'cpu-top5': '1'}
    for i, (arm, selection) in enumerate(selectors.items()):
        root = (MASS_ROOT if weighted else ROOT) / arm
        env = native_environment(base, ctx.environment(base, dict(root=str(root), index=i, arm=arm)))
        require(FLAG not in env and 'STRATA_TRACE' not in env and env.get('STRATA_CPU_WORK_CENSUS', '0') == '0',
                'unexpected observer or inherited decode selector')
        env.update(STRATA_TRACE='1', LD_DEBUG='libs', UR_ENABLE_LAYERS='UR_LAYER_PARAMETER_VALIDATION',
                   UR_LOG_VALIDATION=f'level:warning;flush:warning;output:file,{root / "validation.log"}')
        env.pop('UR_LOG_TRACING', None)
        if selection is not None:
            env[FLAG] = selection
        environments[arm] = env
        plans[arm] = dict(arm=arm, root=str(root),
            command=[binary['path'], '--serve', *args, '--dump-routing', str(root / TRACE)],
            environment_sha256=bank.signature(env), limits=LIMITS)
    normalized = [{k: v.replace(plans[arm]['root'], '<case>') for k, v in env.items() if k != FLAG}
                  for arm, env in environments.items()]
    require(all(env == normalized[0] for env in normalized), 'another native environment setting differs')
    plan = dict(source_commit=revision, source_inputs=dict(files=len(pins), sha256=bank.signature(pins)),
        native_source_commit=native['native_source_commit'], native_build_sha256=identity,
        binary=binary, boot=base['boot'], driver=base['driver'], runtime_manifest=base['runtime_manifest'],
        draft_assets=base['dflash2_assets'], profile=base['expert_ranking'], profile_sha256=base['expert_ranking_sha256'],
        model_assets_sha256=bank.signature(base['model_assets']), host_sha256=bank.signature(host),
        protocol=MASS_PLAN if weighted else PLAN, request=probe, cases=plans)
    return plan, environments, base


def route_evidence(log, data, profile, request, enabled, *, mass=None):
    (header,) = list(re.finditer(footer.HEADER, log, re.M))
    (work,) = list(re.finditer(footer.COPY, log, re.M))
    require(header.end() < work.start() and tuple(map(int, header.groups())) == (
        EXPECTED_PROMPT, 0, EXPECTED_PROMPT, OUTPUT, request['accepted'], request['offered']),
        'short native footer differs from the wire result')
    before = log[:header.start()]
    require(before.count('strata prefill policy: requested=throughput route=cache-window') == 1
            and before.count('strata DFlash2: eager, ') == 1, 'short prefill or drafter route changed')
    omitted = OMITTED.findall(before)
    mass_records = MASS_OMITTED.findall(before)
    require(before.count('strata serve: DFLASH2_CPU_TAIL_MASS ') == len(mass_records),
            'malformed weighted CPU tail marker')
    if mass is not None:
        require(not omitted and len(mass_records) == 1 and mass_records[0][0] == mass,
                'weighted CPU tail selector differs')
        omitted = [mass_records[0][1]]
    else:
        require(not mass_records, 'unexpected weighted CPU tail selector')
    counts = dict(zip(footer.COPY_KEYS, map(int, work.groups()), strict=True))
    require(all(counts[k] == 0 for k in footer.COPY_KEYS[:6]), 'unexpected PCIe expert work')
    windows = [tuple(map(int, w)) for w in WINDOW.findall(before)]
    widths = [n for _, n in windows]
    require(len(windows) > 1 and windows[0] == (EXPECTED_PROMPT - 1, 1)
            and all(1 <= n <= 4 and 0 <= pos <= 262144 - n for pos, n in windows)
            and all(1 <= following - pos <= n for (pos, n), (following, _) in zip(windows, windows[1:]))
            and sum(widths) - len(widths) == request['offered'], 'unexpected verifier window geometry')
    stock = replay.expected_membership(profile)
    jobs, entries, tail, resident = 0, 0, 0, 0
    for i, window in enumerate(replay.window_routes(data, widths)):
        if i == 0:
            anchor_sha256 = bank.signature(window)
        for rows, membership in zip(window, stock, strict=True):
            kept = Counter()
            for row in rows:
                for j, expert in enumerate(row):
                    if (membership >> expert) & 1:
                        resident += 1
                    elif enabled and i > 0 and j >= 5:
                        tail += 1
                    else:
                        kept[expert] += 1
            jobs += len(kept)
            entries += sum(kept.values())
    require((jobs, entries) == (counts['cpu_unique_misses'], counts['cpu_entries'])
            and resident + entries + tail == sum(widths) * 48 * 10
            and omitted == ([str(tail)] if enabled or mass is not None else [])
            and (tail > 0 if enabled else tail == 0),
            'top-five omission, resident work or CPU work differs from the captured ranks')
    return dict(expert_work=counts, first_window_sha256=anchor_sha256,
                omitted_entries=tail, resident_entries=resident, windows=len(windows),
                verifier_rows=sum(widths), route_sha256=sha256(data).hexdigest())


def save(row, *, root=ROOT, key=KEY):
    bank.stage.write(root / 'record.json', row)
    result = bank.previous.read(bank.RESULT)
    result[key] = row
    bank.stage.write(bank.RESULT, result)


def run(row, arm, env, base, weighted=False):
    plan = row['plan']
    case = plan['cases'][arm]
    root = Path(case['root'])
    require(not (root / 'execution.json').exists() and bank.sha(plan['binary']['path']) == plan['binary']['sha256'],
            'require the exact executable and a fresh owned GPU case')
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
                'unexpected native context, KV pool or verifier geometry')
        io.send(model.wire(plan['request']['ids'], OUTPUT))
        parser = model.RequestProtocol(EXPECTED_PROMPT, OUTPUT)
        while parser.done is None:
            parser.feed(io.line(90))
        result['request'] = dict(first_token_sha256=bank.signature(parser.tokens[:1]),
            output_sha256=bank.signature(parser.tokens), generated=len(parser.tokens),
            accepted=int(parser.done[6]), offered=int(parser.done[7]))
        io.send(b'QUIT\n')
        io.exit(90)

    try:
        entry, _, err = owner.run(arm, case['command'], env, bank.P, interaction=exchange, **case['limits'])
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
        trace = root / TRACE
        require(0 < trace.stat().st_size <= LIMITS['file_cap'], 'missing or oversized short route trace')
        mass = {'mass-zero': '0', 'mass-one': '1'}.get(arm) if weighted else None
        result['route'] = route_evidence(log, trace.read_bytes(), plan['profile'], result['request'],
                                         arm in ('cpu-top5', 'mass-one'), mass=mass)
        if arm != 'stock':
            stock = row['outcomes']['stock']
            require(stock['native_identity'] != result['native_identity']
                    and stock['request']['first_token_sha256'] == result['request']['first_token_sha256']
                    and stock['route']['first_window_sha256'] == result['route']['first_window_sha256'],
                    'CPU top-five changed the first output or verifier anchor')
        if mass is not None:
            reference = row['outcomes']['stock' if mass == '0' else 'cpu-top5']
            require(reference['native_identity'] != result['native_identity']
                    and all(reference[k] == result[k] for k in ('request', 'route')),
                    'weighted CPU tail endpoint changed output, routes or draft work')
        result['providers'] = bank.device.loaded_providers(log, dict(environment=env,
            native_validation_probe=base['native_validation_probe'], runtime_manifest=base['runtime_manifest']))
        require(all(bank.sha(p) == h for p, h in plan['draft_assets'].items()), 'draft asset changed')
        basis.comparison.shared.models.model_pins(base['configuration'], base['model_assets'], full=False)
        result.update(complete=True, host_probe_accepted=True)
    except BaseException as error:
        result['error'] = repr(error)
    finally:
        validation.finish(result, owner, cursor, plan['boot'])
        result['passed'] &= result.get('driver_after') == plan['driver']
        row['outcomes'][arm] = result
        closed = result['passed'] and arm == (MASS_ORDER if weighted else ORDER)[-1]
        row.update(stage='closed' if closed else 'partial' if result['passed'] else 'failed',
                   passed=closed, complete=closed, active=bool(owner.active), ownership_closed=result['ownership_closed'])
        save(row, root=MASS_ROOT if weighted else ROOT, key=MASS_KEY if weighted else KEY)
    print({k: result.get(k) for k in ('arm', 'passed', 'fresh_faults', 'error')}, flush=True)
    require(result['passed'], result.get('error') or 'short DFlash2 trial failed')


if __name__ == '__main__':
    weighted = sys.argv[1:2] == ['--weighted']
    action, = sys.argv[2:] if weighted else sys.argv[1:]
    root, key, order = (MASS_ROOT, MASS_KEY, MASS_ORDER) if weighted else (ROOT, KEY, ORDER)
    choices = ('prepare', *order) if weighted else ('prepare-host', 'host', 'prepare', *order)
    require(sys.executable == basis.reference.model.PYTHON and action in choices,
            'select a pinned CPU top-five admission stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        if action in ('prepare-host', 'host'):
            host_stage(action)
        elif action == 'prepare':
            require(not root.exists() and key not in validation.committed(bank.RESULT), 'fresh admission plan required')
            plan, _, _ = inputs(validation.git('rev-parse', 'HEAD').decode().strip(), weighted)
            for case in plan['cases'].values():
                for sub in ('tmp', 'cache'):
                    (Path(case['root']) / sub).mkdir(parents=True, mode=0o700)
            save(dict(plan=plan, stage='prepared', outcomes={}, active=False, ownership_closed=True,
                      passed=False, complete=False, speed_eligible=False), root=root, key=key)
        else:
            row = bank.previous.read(root / 'record.json')
            require(row == validation.committed(bank.RESULT, (key,)) and not row['active'] and row['ownership_closed']
                    and row['stage'] in ('prepared', 'partial') and tuple(row['outcomes']) == order[:order.index(action)]
                    and all(o['passed'] for o in row['outcomes'].values()), 'commit the preceding successful stage')
            plan, environments, base = inputs(row['plan']['source_commit'], weighted)
            require(plan == row['plan'], 'a frozen admission input changed')
            run(row, action, environments[action], base, weighted)
