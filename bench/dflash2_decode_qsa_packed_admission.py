"""Check same-build DFlash2 dispatch before comparing sustained generation."""

import fcntl
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
import dflash2_decode_qsa_packed_build as build
from dflash2_decode_stock_global_restore import check_loader
import dflash2_prefill_ple_prefix_successor_continuation as donor
import dflash2_primary_checks as checks
from check_dflash2_model import request_ids, wire
from engine_once import native_environment

bank, require = build.bank, build.require
validation = bank.basis.validation
device = donor.primary.speed.generation.model
THIS = str(Path(__file__).resolve().relative_to(bank.P))
KEY = 'dflash2_decode_qsa_packed_admission_v1'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('host-build', 'host', 'taps', 'reference', 'packed')
FLAG = 'STRATA_SYCL_DECODE_QSA_PACKED_TOPK'
POLICY = 'sycl_verify_window_policy_test'
CAPTURE = re.compile(r'strata verify: captured the (\d+)-token window in (\d+) event-completed segments')
PHASE = re.compile(r'strata verify: phase=(prompt|decode) tokens=(\d+) q6_reference_calls=\d+ q6_columns_calls=\d+')
TOPK = re.compile(r'strata verify QSA_TOPK: phase=(prompt|decode) tokens=(\d+) reference_calls=(\d+) packed_calls=(\d+)')
PLAN = dict(order=list(ORDER), scope='Exact V3 direct-I/O launch, immutable packed choice and unchanged prefill.',
            checks='Host phase policy and traced tap fixture. Match both prompt and decode captures, all 48 layers '
                   'per graph group, generated token IDs and draft counts in two bounded fresh processes.',
            stop='Stop on a failed arm, unqualified ownership, provider change, runtime error or fresh Xe fault.',
            limits='One short thinking request per model process. This checks dispatch and parity only.')


def routes(text, enabled):
    rows = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        capture = CAPTURE.fullmatch(line)
        if capture is None:
            continue
        phase, qsa = [pattern.fullmatch(value) for pattern, value in
                      zip((PHASE, TOPK), lines[i + 1:i + 3], strict=True)]
        require(phase and qsa and phase.groups() == qsa.groups()[:2] and capture[1] == qsa[2],
                'missing selector counts or phase binding for a finalized verifier capture')
        width, ref, packed = map(int, qsa.groups()[1:])
        groups, remainder = divmod(int(capture[2]) - 1, 48)
        selected = enabled and phase[1] == 'decode' and width <= 4
        require(1 <= width <= 8 and 1 <= groups <= 2 and not remainder
                and (ref, packed) == ((0, 12 * groups) if selected else (12 * groups, 0)),
                'unexpected selector or incomplete layer coverage')
        rows.append(dict(phase=phase[1], width=width, reference_calls=ref, packed_calls=packed))
    require(len(rows) == sum(line.startswith('strata verify QSA_TOPK: ') for line in lines)
            and any(row['phase'] == 'prompt' for row in rows)
            and any(row['phase'] == 'decode' and row['width'] <= 4 for row in rows),
            'need actual finalized prefill and eligible decode captures')
    return rows


def binary(path):
    return dict(path=str(path), bytes=Path(path).stat().st_size, sha256=bank.sha(path))


def host_inputs():
    native = bank.previous.read(build.ROOT / 'record.json')
    ninja = next(p for p in native['build_tools'] if Path(p).name == 'ninja')
    obj = f'CMakeFiles/{POLICY}.dir/{build.POLICY_TEST}.o'
    lines = subprocess.check_output([ninja, '-t', 'deps', obj], cwd=build.ROOT / 'build',
                                    text=True, timeout=15).strip().splitlines()
    head, *paths = lines
    require(head.startswith(obj + ': ') and head.endswith('(VALID)') and paths,
            'missing compiler dependencies for the fresh host policy test')
    allowed = native['actual_inputs']['compiled'] | {str(build.TREE / p): h for p, h in native['source_files'].items()}
    actual = {p: bank.sha(p) for p in (line.strip() for line in paths)}
    require(str(build.TREE / build.POLICY_TEST) in actual and all(allowed.get(p) == h for p, h in actual.items()),
            'host compiler used an unpinned source or header')
    return dict(files=len(actual), sha256=bank.signature(actual))


def inputs(revision):
    native = bank.previous.read(build.ROOT / 'record.json')
    require(build.timing.wait.retained.closed(native, 'built'), 'require the coherently rebuilt packed selector')
    build.context().check(native)
    base = donor.speed_receipt()
    require(base['binary'] == native['base_binary'] and base['native_source_commit'] == native['native_base_commit']
            and base['native_build_sha256'] == native['base_build_sha256'] and base['driver'] == native['driver']
            and base['boot'] == checks.BOOT.read_text().strip()
            and native['driver'] == build.builder.guards.driver_guard(), 'the measured V3 runtime or boot changed')
    paths = set(native['controller_sources']) | {p for p in base['sources'] if p.endswith('.py')}
    paths.update((THIS, build.THIS, donor.THIS, checks.THIS, 'tools/strata_tokenizer.py',
                  'tools/sycl/measurement_environment.json', 'data/expert-profile.bin'))
    pins = bank.stage.source.pin(bank.P, sorted(paths))['source_sha256']
    require(bank.stage.hashed(dict(bank.stage.source.blobs(bank.P, revision, pins))) == pins
            and all(pins.get(p) == digest for p, digest in native['controller_sources'].items())
            and pins['data/expert-profile.bin'] == base['sources']['data/expert-profile.bin'],
            'commit the exact admission inputs and retain the measured expert rank')
    bank.basis.comparison.shared.models.model_pins(base['configuration'], base['model_assets'], full=False)
    runtime = base['runtime_manifest']
    providers = bank.previous.read(Path(runtime['path']))
    require(bank.sha(runtime['path']) == runtime['sha256'] and len(providers) == runtime['files']
            and all(bank.sha(p) == h for p, h in (providers | base['dflash2_assets']).items()),
            'the qualified runtime or draft assets changed')

    prior = base['plans'][0]
    env = donor.speed.experiment().environment(base, prior)
    require(prior['arm'] == 'direct' and bank.signature(env) == prior['environment_sha256']
            and env[build.timing.SELECTOR] == '0' and FLAG not in env,
            'reproduce the original direct-reader environment')
    settings = validation.committed(bank.P / 'tools/sycl/measurement_environment.json')['environment']
    safety = ('EnableDirectSubmission', 'NEOReadDebugKeys', 'ONEAPI_DEVICE_SELECTOR',
              'STRATA_SYCL_PREFILL_SAME_QUEUE', 'STRATA_SYCL_VERIFY_NATIVE_CAPTURE',
              'UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD', 'ZES_ENABLE_SYSMAN')
    require(all(env[k] == settings[k] for k in safety), 'preserve the qualified runtime safety settings')
    pack = request_ids(Path(base['configuration']['tokenizer']))
    require(1 <= pack['prompt_tokens'] <= 128 and pack['generated'] == 32 and pack['thinking'],
            'expected a bounded thinking prompt and short-input weights')

    cmake = native['recipe']['configure'][0]
    host = build.ROOT / 'build' / POLICY
    plans, environments = {}, {}
    for step in ORDER:
        root = ROOT / step
        if step in ('host-build', 'host'):
            candidate = binary(cmake) if step == 'host-build' else None
            args = ([cmake, '--build', str(host.parent), '--target', POLICY, '--parallel', '1']
                    if step == 'host-build' else [str(host)])
            child = dict(native['recipe']['environment'])
            limits = bank.device.HOST
        else:
            fixture = step == 'taps'
            candidate = native['binaries']['sycl_dflash2_test' if fixture else 'strata']
            args = [candidate['path']] if fixture else [candidate['path'], '--serve', *base['validated_dflash2_args']]
            child = native_environment(base, {k: v.replace(prior['root'], str(root)) for k, v in env.items()})
            child.update({FLAG: '1' if step == 'packed' else '0', 'STRATA_TRACE': '1', 'LD_DEBUG': 'libs',
                          'UR_LOG_VALIDATION': f'level:warning;flush:warning;output:file,{root / "validation.log"}',
                          'UR_ENABLE_LAYERS': 'UR_LAYER_PARAMETER_VALIDATION'})
            child.pop('UR_LOG_TRACING', None)
            if fixture:
                child['UR_ENABLE_LAYERS'] = 'UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION'
                child['UR_LOG_TRACING'] = 'level:info;flush:info;output:stderr'
            limits = bank.device.SMALL if fixture else device.LIMITS
        child.update(TMPDIR=str(root / 'tmp'), XDG_CACHE_HOME=str(root / 'cache'))
        plans[step] = dict(command=args, executable=candidate, environment_sha256=bank.signature(child), limits=limits)
        environments[step] = child
    frozen = dict(source_commit=revision, source_files=len(pins), source_sha256=bank.signature(pins), plan=PLAN,
                  native_source_commit=native['native_source_commit'], build_sha256=bank.signature(build.builder.compact(native)),
                  boot=base['boot'], driver=base['driver'], runtime_manifest=runtime, prompt=pack, cases=plans)
    return frozen, environments, base


def save(row):
    bank.stage.write(ROOT / 'record.json', row)
    data = bank.previous.read(bank.RESULT)
    data[KEY] = row
    bank.stage.write(bank.RESULT, data)


def run(row, env, base, step):
    root, case = ROOT / step, row['cases'][step]
    candidate = row['outcomes']['host-build']['executable'] if step == 'host' else case['executable']
    require(not (root / 'ownership.json').exists() and binary(case['command'][0]) == candidate,
            'start only a new owner with the pinned executable')
    if step == 'host-build':
        require(not Path(row['cases']['host']['command'][0]).exists(), 'the policy test must be freshly built')
    if step == 'host':
        require(host_inputs() == row['outcomes']['host-build']['compiler_inputs'], 'host policy inputs changed')
    cursor, = [line.removeprefix('-- cursor: ') for line in subprocess.check_output(
        ['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'], text=True, timeout=15).splitlines()
        if line.startswith('-- cursor: ')]
    owner = device.owner_module.Owner(root / 'owned', lambda: bank.stage.write(
        root / 'ownership.json', dict(active=bool(owner.active), commands=owner.commands)))
    outcome = dict(host_probe_accepted=False)
    model = step in ('reference', 'packed')

    def interact(io, _entry):
        info = {}
        while (line := io.line(600)).startswith('INFO '):
            info.update(field.split('=', 1) for field in line.split()[1:])
        require(line == 'READY 262144 stop' and all(info.get(k) == v for k, v in device.INFO.items()),
                'the context, KV layout or model placement changed')
        ids, output = (row['prompt'][key] for key in ('ids', 'generated'))
        require(sha256(wire(ids, output)).hexdigest() == row['prompt']['wire_sha256'], 'request bytes changed')
        outcome['request'] = device.request(io, ids, output)
        io.send(b'QUIT\n')
        io.exit(90)

    try:
        entry, out, err = owner.run(step, case['command'], env, bank.P,
                                    interaction=interact if model else None, **case['limits'])
        outcome['native_exit_code'] = entry['exit_code']
        require(device.owner_module.closed(entry) and entry['exit_code'] == 0, 'owned command did not close cleanly')
        if step == 'host-build':
            outcome['executable'] = binary(Path(row['cases']['host']['command'][0]))
            outcome['compiler_inputs'] = host_inputs()
        elif step == 'host':
            checks_line, = re.findall(r'^verify-window-policy: passed \S.*$', out.read_text(), re.M)
            outcome['checks'] = checks_line
        else:
            text, warnings = err.read_text(), root / 'validation.log'
            proof = validation.preload_evidence(text, entry['pid'])
            require(proof['loader'] == base['native_validation_probe']['loader']['path']
                    and (not warnings.exists() or warnings.stat().st_size == 0)
                    and not re.search(r'(?m)^strata mtp: .*loaded|teardown uncertain', text),
                    'unexpected drafter or runtime validation')
            bank.device.diagnostics.diagnostics(text, entry['pid'])
            outcome.update(validation=proof, providers=bank.device.loaded_providers(text, dict(base, environment=env)))
            if model:
                profile = base['validated_dflash2_args']
                profile = profile[profile.index('--expert-profile') + 1]
                check_loader(text, profile, per_layer=True)
                require(text.count('strata prefill policy: requested=throughput route=cache-window') == 1
                        and text.count('strata DFlash2: eager, ') == 1
                        and outcome['request']['generated'] == row['prompt']['generated']
                        and outcome['request']['accepted'] > 0, 'expected short prefill and actual draft acceptance')
                captures = routes(text, step == 'packed')
                outcome['captures'] = captures
                if step == 'packed':
                    old = row['outcomes']['reference']
                    require(outcome['request'] == old['request']
                            and [(c['phase'], c['width']) for c in captures]
                            == [(c['phase'], c['width']) for c in old['captures']],
                            'generated token IDs, draft counts or capture shapes differ')
            else:
                require('urEnqueueKernelLaunch' in text, 'missing device activity in the traced tap fixture')
                outcome.update(checks.coverage('sycl_dflash2_test', out.read_text()))
        outcome['host_probe_accepted'] = True
    except Exception as error:
        outcome['error'] = repr(error)
    finally:
        validation.finish(outcome, owner, cursor, row['boot'])
        outcome['passed'] &= outcome.get('driver_after') == row['driver']
        row['outcomes'][step] = outcome
        complete = outcome['passed'] and step == ORDER[-1]
        row.update(stage='closed' if complete else 'running' if outcome['passed'] else 'failed',
                   complete=complete, passed=complete, ownership_closed=outcome['ownership_closed'])
        save(row)
    require(outcome['passed'], outcome.get('error', 'packed selector admission failed'))
    print(f'Packed QSA {step} passed.', flush=True)


def main(action):
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('prepare', *ORDER),
            'use the pinned interpreter and one admission step')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build.builder.guards.no_model_owners([])
        if action == 'prepare':
            require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'inspect any previous admission')
            row, _, _ = inputs(validation.git('rev-parse', 'HEAD').decode().strip())
            for step in ORDER:
                for name in ('tmp', 'cache'):
                    (ROOT / step / name).mkdir(mode=0o700, parents=True)
            save(dict(row, stage='prepared', outcomes={}, complete=False, passed=False, ownership_closed=True))
            print('Commit the packed QSA admission plan before running its first step.', flush=True)
        else:
            row = bank.previous.read(ROOT / 'record.json')
            frozen, env, base = inputs(row['source_commit'])
            require(row == validation.committed(bank.RESULT, (KEY,)) and all(row[k] == v for k, v in frozen.items())
                    and row['ownership_closed'] and row['stage'] in ('prepared', 'running')
                    and list(row['outcomes']) == list(ORDER[:ORDER.index(action)]), 'commit the exact preceding stage')
            run(row, env[action], base, action)


if __name__ == '__main__':
    main(*sys.argv[1:])
