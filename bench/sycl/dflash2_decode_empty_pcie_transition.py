"""Validate request-local PCIe graph switching on the isolated decode build."""

import fcntl
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dflash2_decode_empty_pcie_build as candidate
import dflash2_prefill_mode16_context as context
from sycl import decode_empty_pcie as screen
from engine_once import native_environment
from native_request_protocol import RequestProtocol

build, variant = candidate.build, candidate.VARIANT
bank, validation, require = build.bank, build.validation, build.require
retained, primary = screen.retained, screen.primary
footer = primary.footer
device = primary.speed.generation.model
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
PREVIOUS_KEY = 'dflash2_decode_empty_pcie_transition_v1'
PREVIOUS = '283a782e98cd245da290f5ef5b5bf6fa4526293f'
KEY = 'dflash2_decode_empty_pcie_transition_v2'
ROOT = bank.B / KEY.replace('_', '-')
HOST_KEY = 'dflash2_decode_empty_pcie_host_v2'
HOST_ROOT = bank.B / HOST_KEY.replace('_', '-')
BUILT = '1347d86445a7907555f0856c9911184033fd5f99'
FAILED_HOST = '0e40a113b1ef2acda5265b6292467c2cd9f801dd'
HOST_LIMITS = dict(wall=30, cpu=30, rss_cap=1 << 30, text_cap=256 << 10,
                   file_cap=1 << 20, total_cap=2 << 20)
HOST_STDOUT = ('verify-window-policy: passed selections=30 centering=18 native-half=26 dpas-head=1 '
               'dpas-dense=4 phase-roundtrip=1 invalid-keys=4 retirement=1 route-budget=64\n')
FLAG = 'STRATA_SYCL_DECODE_OMIT_EMPTY_PCIE'
CASES = ('0', '0.25', '0')
READ, OUTPUT = 82, 32
LIMITS = dict(wall=700, cpu=1800, rss_cap=104 << 30, text_cap=12 << 20,
              file_cap=24 << 20, total_cap=48 << 20)
OMISSION = re.compile(r'^strata serve: SYCL_DECODE_EMPTY_PCIE share=(\d+) windows=(\d+) omitted=(\d+)$', re.M)
CAPTURE = re.compile(r'^strata verify KV_PLAN: phase=(prompt|decode) tokens=(\d+) .*$', re.M)
PLAN = dict(shares=list(CASES), output_cap=OUTPUT, thinking=True, limits=LIMITS, native_trace=True,
            status='Bounded serving correctness check in one native process, including the positive copy path.',
            gates='Require fresh input for each request, one set of prompt captures, and new decode captures '
                  'at both changes. Check completed ordinary Arena copies and decode omission by request. '
                  'The two zero-share requests must return the same IDs and draft counts.',
            stopping='One owned process. Preserve the first failed outcome and do not retry it in place.',
            retention='Keep request and route summaries through the phase-specific speed decision. '
                      'Review the owned output after committing the transition result.')


def wire(ids_csv, share):
    return f'GEN {OUTPUT} pcie_frac={share} {ids_csv}\n'.encode('ascii')


def candidate_build():
    native = bank.previous.read(variant.root / 'record.json')
    build.check(native, variant=variant)
    failed = bank.previous.historic(FAILED_HOST, variant.key)
    original = bank.previous.historic(BUILT, variant.key)
    require(build.builder.compact(native) == failed and native[variant.host_label]['passed'] is False,
            'preserve the committed first host failure')
    *compiler, attempt = native['commands']
    require(attempt.get('error') == "RuntimeError('artifact cap')" and attempt['exit_code'] == 0
            and attempt['direct_child_reaped'] and attempt['session_empty']
            and not (attempt['errors'] or attempt['cleanup'] or attempt['observation_complete']),
            'require the identified budget failure and terminal host ownership')
    completed = dict(native, commands=compiler, ownership_closed=all(map(build.builder.ownership.closed, compiler)))
    del completed[variant.host_label]
    require(build.legacy.retained.closed(completed, 'built') and build.builder.compact(completed) == original,
            'recover the original closed build unchanged')
    return native, bank.signature(original), bank.signature(failed)


def host():
    require(not HOST_ROOT.exists() and HOST_KEY not in validation.committed(bank.RESULT),
            'one isolated host observation only')
    native, digest, failed = candidate_build()
    revision = validation.git('rev-parse', 'HEAD').decode().strip()
    sources = {}
    for path in (THIS, 'tools/sycl/measurement_owner.py'):
        current = (bank.P / path).read_bytes()
        require(current == validation.git('show', f'{revision}:{path}'), 'commit the host runner: ' + path)
        sources[path] = sha256(current).hexdigest()
    binary = native['binaries'][variant.host_target]
    row = dict(source_commit=revision, sources=sources, native_build_sha256=digest,
               failed_host_sha256=failed, binary=binary, environment_sha256=bank.signature(native['recipe']['environment']),
               planned_output=HOST_STDOUT.strip(), limits=HOST_LIMITS, stage='running', complete=False,
               passed=False, active=False, ownership_closed=True)
    HOST_ROOT.mkdir(mode=0o700)
    bank.stage.write(HOST_ROOT / 'plan.json', row)
    owner_type = build.builder.ownership
    owner = owner_type.Owner(HOST_ROOT / 'owned', lambda: bank.stage.write(
        HOST_ROOT / 'execution.json', dict(active=bool(owner.active), commands=owner.commands)))
    try:
        entry, out, err = owner.run('policy', [binary['path']], native['recipe']['environment'],
                                    variant.tree, **HOST_LIMITS)
        row.update(native_exit_code=entry['exit_code'], observation_error=entry.get('error'))
        require(owner_type.closed(entry) and entry['exit_code'] == 0 and not err.read_bytes()
                and out.read_text() == HOST_STDOUT and bank.sha(binary['path']) == binary['sha256'],
                'same-build policy fixture did not return its complete marker')
        row.update(stage='closed', complete=True, passed=True)
    except BaseException as error:
        row.update(stage='failed', error=repr(error))
    finally:
        row.update(ownership_closed=owner.active is None and all(map(owner_type.closed, owner.commands)),
                   active=owner.active is not None)
        save(row, root=HOST_ROOT, key=HOST_KEY)
    require(row['passed'], row.get('error', 'host policy check failed'))


def inputs(revision):
    native, native_digest, first_host = candidate_build()
    checked_host = validation.committed(bank.RESULT, (HOST_KEY,))
    require(checked_host == bank.previous.read(HOST_ROOT / 'record.json')
            and build.legacy.retained.closed(checked_host, 'closed')
            and checked_host['native_exit_code'] == 0 and checked_host['native_build_sha256'] == native_digest
            and checked_host['binary'] == native['binaries'][variant.host_target]
            and checked_host['failed_host_sha256'] == first_host,
            'require the closed same-build host policy check')
    base = retained.closed_jit_baseline()
    require(native['base_binary'] == base['binary'] and native['base_build_sha256'] == base['native_build_sha256'],
            'candidate and speed reference must share the same pinned donor')
    original = bank.previous.read(screen.ROOT / 'record.json')
    control = screen.experiment()
    observed = control.compact(original)
    require(observed == validation.committed(bank.RESULT, (screen.KEY,)), 'the closed same-image screen differs from Git')
    prior = original['plans'][0]
    env = control.environment(original, prior)
    require(prior['arm'] == 'inline' and bank.signature(env) == prior['environment_sha256']
            and env['STRATA_SYCL_VERIFY_ARENA_COPY'] == '1' and env[screen.SELECTOR] == '0'
            and env.get('STRATA_SYCL_VERIFY_OVERLAP', '1') == '1' and FLAG not in env and 'STRATA_TRACE' not in env,
            'unexpected inherited verifier policy')
    env = native_environment(base, {k: v.replace(prior['root'], str(ROOT)) for k, v in env.items()})
    env.update({FLAG: '1', 'LD_DEBUG': 'libs', 'UR_ENABLE_LAYERS': 'UR_LAYER_PARAMETER_VALIDATION',
                'UR_LOG_VALIDATION': f'level:warning;flush:warning;output:file,{ROOT / "validation.log"}'})
    args = list(base['validated_dflash2_args'])
    flags = {'--pcie-frac': '0', '--short-read': '128', '--prompt-cache': '1', '--prompt-cache-every': '0',
             '--conversation-cache-mib': '0', '--draft': 'dflash2', '--spec': '4', '--adapt-swaps': '0'}
    require(all(args.count(k) == 1 and args[args.index(k) + 1] == v for k, v in flags.items())
            and '--no-spec-split' in args and '--no-token-graph' in args and '--mtp' not in args,
            'unexpected DFlash2 startup or cache policy')
    args[args.index('--prompt-cache') + 1] = '0'
    ids = context.reset_prompt()
    require(len(ids) == READ, 'the pinned short thinking prompt changed')
    ids_csv = ','.join(map(str, ids))
    commands = [wire(ids_csv, share) for share in CASES]
    pins = control.pins(revision)
    paths = (THIS, context.THIS, 'tools/sycl/check_dflash2_model.py', 'tools/sycl/native_request_protocol.py',
             'tools/sycl/engine_once.py', 'tools/sycl/measurement_owner.py', 'tools/sycl/ur_validation.py',
             'tools/sycl/prefill_window_device.py')
    for name in {*paths, *native['controller_sources']}:
        current = (bank.P / name).read_bytes()
        require(current == validation.git('show', f'{revision}:{name}'), 'commit the native request input: ' + name)
        pins[name] = sha256(current).hexdigest()
    require(all(pins[k] == v for k, v in native['controller_sources'].items()), 'a build controller changed')
    binary = native['binaries']['strata']
    command = [binary['path'], '--serve', *args]
    requests = [sha256(data).hexdigest() for data in commands]
    previous = validation.committed(bank.RESULT, (PREVIOUS_KEY,))
    failure = previous['outcome']
    original_root = str(bank.B / PREVIOUS_KEY.replace('_', '-'))
    require(previous == bank.previous.historic(PREVIOUS, PREVIOUS_KEY) and previous['stage'] == 'failed'
            and previous['ownership_closed'] and not previous['active'] and not failure['fresh_faults']
            and failure['native_exit_code'] == 0 and failure['error'] == "RuntimeError('wrong request extent, draft or short route')"
            and previous['binary'] == binary and previous['native_build_sha256'] == native_digest
            and previous['command'] == command and previous['request_sha256'] == requests
            and previous['prompt_ids_csv'] == ids_csv
            and previous['environment_sha256'] == bank.signature({k: v.replace(str(ROOT), original_root) for k, v in env.items()}),
            'preserve the original rejected gate and change only the diagnostic trace')
    env['STRATA_TRACE'] = '1'
    frozen = dict(source_commit=revision, source_inputs=dict(files=len(pins), sha256=bank.signature(pins)),
                  binary=binary, native_source_commit=native['native_source_commit'],
                  native_build_sha256=native_digest, host_sha256=bank.signature(checked_host),
                  screen_sha256=bank.signature(observed),
                  boot=base['boot'], driver=base['driver'], command=command,
                  environment_sha256=bank.signature(env), read_tokens=READ, plan=PLAN,
                  prompt_ids_csv=ids_csv, request_sha256=requests,
                  previous_failure=dict(commit=PREVIOUS, sha256=bank.signature(previous)))
    return frozen, env, base


def send_request(io, data):
    io.send(data)
    parser = RequestProtocol(READ, OUTPUT)
    while parser.done is None:
        parser.feed(io.line(120))
    return dict(output_sha256=bank.signature(parser.tokens), accepted=int(parser.done[6]), offered=int(parser.done[7]))


def routes(text, requests):
    require(text.count('strata verify: ordinary-Arena copy enabled mode=0 ') == 1
            and 'strata verify: early PCIe expert graph enabled ' not in text,
            'expected ordinary Arena copy and inline graphs')
    headers, omissions = list(re.finditer(footer.HEADER, text, re.M)), list(OMISSION.finditer(text))
    require(len(headers) == len(omissions) == len(requests) == len(CASES), 'incomplete native request evidence')
    start, results = 0, []
    for index, (header, omit, request, share) in enumerate(zip(headers, omissions, requests, (0, 64, 0), strict=True)):
        frame = text[start:header.start()]
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        require(header.end() <= omit.start() < end
                and tuple(map(int, header.groups())) == (READ, 0, READ, OUTPUT, request['accepted'], request['offered'])
                and request['accepted'] > 0 and request['offered'] >= request['accepted']
                and frame.count('strata prefill policy: requested=throughput route=cache-window') == 1
                and frame.count('strata DFlash2: eager, ') == 1, 'wrong request extent, draft or short route')
        copy = re.fullmatch(footer.COPY, text[header.end():omit.start()].strip())
        require(copy is not None, 'missing per-request copy footer')
        copied = dict(zip(footer.COPY_KEYS, map(int, copy.groups()), strict=True))
        require(copied['cpu_unique_misses'] > 0 and copied['cpu_entries'] >= copied['cpu_unique_misses'],
                'missing counted CPU expert work')
        actual, windows, omitted = map(int, omit.groups())
        require(actual == share and windows > 0, 'wrong effective share or missing decode work')
        if share:
            require(omitted == 0 and
                    0 < copied['submitted_blobs'] == copied['completed_blobs'] == copied['host_view_groups'] == copied['gpu_miss_groups']
                    and 0 < copied['submitted_bytes'] == copied['completed_bytes'], 'positive-share copy did not conserve')
        else:
            require(omitted == windows and not any(copied[k] for k in footer.COPY_KEYS[:6]),
                    'zero-share decode did not omit every window or unexpectedly copied an expert')
        captures = CAPTURE.findall(frame)
        prompt = sorted(int(width) for phase, width in captures if phase == 'prompt')
        decode = sorted(int(width) for phase, width in captures if phase == 'decode')
        require(prompt == ([1, 4] if index == 0 else []) and decode,
                'prompt captures changed or decode did not capture after the share change')
        results.append(dict(effective_share=actual, windows=windows, omitted=omitted, copies=copied,
                            prompt_capture_widths=prompt, decode_capture_widths=decode))
        start = omit.end()
    require(not CAPTURE.search(text[start:]) and requests[0] == requests[2],
            'unexpected late capture, zero-share token IDs or draft counts changed')
    return results


def save(row, *, root=ROOT, key=KEY):
    bank.stage.write(root / 'record.json', row)
    result = bank.previous.read(bank.RESULT)
    result[key] = row
    bank.stage.write(bank.RESULT, result)


def run(row, env, commands, base):
    cursor, = [line.removeprefix('-- cursor: ') for line in subprocess.check_output(
        ['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'], text=True, timeout=15).splitlines()
        if line.startswith('-- cursor: ')]
    owner_type = device.owner_module
    owner = owner_type.Owner(ROOT / 'owned', lambda: bank.stage.write(
        ROOT / 'execution.json', dict(active=bool(owner.active), commands=owner.commands)))
    outcome = dict(host_probe_accepted=False, requests=[])

    def interact(io, _entry):
        info = {}
        while (line := io.line(420)).startswith('INFO '):
            info.update(field.split('=', 1) for field in line.split()[1:])
        require(line == 'READY 262144 stop' and all(info.get(k) == v for k, v in device.INFO.items())
                and info.get('conversation_cache_mib') == '0', 'unexpected native layout or conversation cache')
        for data in commands:
            outcome['requests'].append(send_request(io, data))
        io.send(b'QUIT\n')
        io.exit(90)

    try:
        entry, _, err = owner.run('transition', row['command'], env, bank.P, interaction=interact, **LIMITS)
        outcome['native_exit_code'] = entry['exit_code']
        require(owner_type.closed(entry) and entry['exit_code'] == 0, 'incorrect native exit or owned teardown')
        text, warnings = err.read_text(), ROOT / 'validation.log'
        proof = validation.preload_evidence(text, entry['pid'])
        require(proof['loader'] == base['native_validation_probe']['loader']['path']
                and (not warnings.exists() or warnings.stat().st_size == 0)
                and not re.search(r'(?m)^strata mtp: .*loaded|UR_RESULT_ERROR_|ZE_RESULT_ERROR_|teardown uncertain', text),
                'unexpected MTP fallback or native validation diagnostic')
        outcome['providers'] = bank.device.loaded_providers(text, dict(base, environment=env))
        retained.jit_profile(text, base['expert_ranking'])
        outcome.update(validation=proof, routes=routes(text, outcome['requests']))
        bank.basis.comparison.shared.models.model_pins(base['configuration'], base['model_assets'], full=True)
        outcome['host_probe_accepted'] = True
    except BaseException as error:
        outcome['error'] = repr(error)
    finally:
        validation.finish(outcome, owner, cursor, row['boot'])
        outcome['passed'] &= outcome.get('driver_after') == row['driver']
        row.update(outcome=outcome, stage='closed' if outcome['passed'] else 'failed', complete=outcome['passed'],
                   passed=outcome['passed'], ownership_closed=outcome['ownership_closed'], active=owner.active is not None)
        save(row)
    require(outcome['passed'], outcome.get('error', 'transition postcondition failed'))


def main(action):
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('host', 'prepare', 'run'),
            'select the pinned host, preparation or execution stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build.builder.guards.no_model_owners([])
        if action == 'host':
            host()
        elif action == 'prepare':
            require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'one fresh transition case only')
            row, _, _ = inputs(validation.git('rev-parse', 'HEAD').decode().strip())
            for name in ('tmp', 'cache'):
                (ROOT / name).mkdir(mode=0o700, parents=True)
            save(dict(row, stage='prepared', passed=False, complete=False, active=False, ownership_closed=True))
        else:
            row = bank.previous.read(ROOT / 'record.json')
            frozen, env, base = inputs(row['source_commit'])
            require(row == validation.committed(bank.RESULT, (KEY,)) and all(row[k] == v for k, v in frozen.items())
                    and row['stage'] == 'prepared' and row['ownership_closed'] and not row['active']
                    and not (ROOT / 'execution.json').exists(), 'commit the fresh and exact transition inputs')
            commands = [wire(row['prompt_ids_csv'], share) for share in CASES]
            require([sha256(data).hexdigest() for data in commands] == row['request_sha256'],
                    'the committed native frames changed')
            run(row, env, commands, base)


if __name__ == '__main__':
    main(*sys.argv[1:])
