"""Validate DFlash2 residency and short-request parity on the smaller-KV build."""

import fcntl
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
import dflash2_decode_small_kv_build as build
import dflash2_prefill_ple_prefix_successor_continuation as reference
from check_dflash2_model import request_ids, wire
from dflash2_decode_stock_global_restore import check_loader
from engine_once import native_environment

bank, validation, require = build.bank, build.validation, build.require
device = reference.primary.speed.generation.model
THIS = str(Path(__file__).resolve().relative_to(bank.P))
KEY = 'dflash2_decode_small_kv_admission_v1'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('standard', 'smaller')
RESIDENCY = dict(standard='20480', smaller='12288')
FLAG = 'STRATA_SYCL_DFLASH2_KV_12288'
KV_STATS = re.compile(r'^strata serve: KV streaming: (\d+\.\d+)% of (\d+) block reads hit VRAM, '
                      r'(\d+\.\d+) MiB read from RAM$', re.M)
PLAN = dict(order=list(ORDER),
            scope='Same rebuilt V3 executable, direct PLE, 262144 logical context and fixed expert allocation.',
            gates='Switch only the start-time small KV selector. Verify actual resident cells, 1256 expert '
                  'slots, 82 read tokens, 32 output IDs, draft counts, KV footer and closed owners.',
            limits='Bounded thinking-on route check only. Long throughput, 262144 physical fill, reject/rewind '
                   'and RESTORE require separate checks. Report free VRAM and requested KV payload separately.')


def inputs(revision):
    native = bank.previous.read(build.ROOT / 'record.json')
    build.check(native)
    fixture = native.get('fixture', {})
    require(build.retained.timing.wait.retained.closed(native, 'built') and fixture.get('passed')
            and fixture['ownership_closed'] and not fixture['fresh_faults']
            and fixture['binary'] == native['binaries'][build.TARGET],
            'complete the same-build resident KV device check')
    base = reference.speed_receipt()
    require(base['binary'] == native['base_binary'] and base['native_build_sha256'] == native['base_build_sha256']
            and base['native_source_commit'] == native['native_base_commit'] and base['driver'] == native['driver']
            and base['boot'] == build.checks.BOOT.read_text().strip()
            and native['driver'] == build.builder.guards.driver_guard(), 'the measured V3 runtime changed')
    dependencies = {*native['controller_sources'], *(p for p in base['sources'] if p.endswith('.py')),
                    THIS, reference.THIS, 'tools/sycl/check_dflash2_model.py', 'tools/sycl/engine_once.py',
                    'tools/strata_tokenizer.py', 'tools/sycl/measurement_environment.json',
                    'bench/dflash2_decode_stock_global_restore.py', 'data/expert-profile.bin'}
    pins = build.source.pin(bank.P, sorted(dependencies))['source_sha256']
    require(bank.stage.hashed(dict(build.source.blobs(bank.P, revision, pins))) == pins
            and all(pins.get(p) == digest for p, digest in native['controller_sources'].items())
            and pins['data/expert-profile.bin'] == base['sources']['data/expert-profile.bin'],
            'require committed controller, helpers and the original expert rank')
    bank.basis.comparison.shared.models.model_pins(base['configuration'], base['model_assets'], full=False)
    runtime = base['runtime_manifest']
    providers = bank.previous.read(Path(runtime['path']))
    require(bank.sha(runtime['path']) == runtime['sha256'] and len(providers) == runtime['files']
            and all(bank.sha(p) == h for p, h in (providers | base['dflash2_assets']).items()),
            'the runtime or DFlash2 assets changed')
    prior = base['plans'][0]
    original = reference.speed.experiment().environment(base, prior)
    require(prior['arm'] == 'direct' and bank.signature(original) == prior['environment_sha256']
            and original[build.retained.timing.SELECTOR] == '0'
            and original.get('STRATA_SYCL_DECODE_KV_COALESCED', '0') == '0'
            and original.get(FLAG, '0') == '0' and 'STRATA_KV_MAIN_OFF' not in original,
            'use the measured direct-reader scalar KV environment')
    safety = validation.committed(bank.P / 'tools/sycl/measurement_environment.json')['environment']
    for name in ('EnableDirectSubmission', 'NEOReadDebugKeys', 'ONEAPI_DEVICE_SELECTOR',
                 'STRATA_SYCL_PREFILL_SAME_QUEUE', 'STRATA_SYCL_VERIFY_NATIVE_CAPTURE',
                 'UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD', 'ZES_ENABLE_SYSMAN'):
        require(safety[name] == original[name], 'the inherited runtime safety setting changed: ' + name)
    args = list(base['validated_dflash2_args'])
    for flag, value in (('--kv', 'int8'), ('--kv-resident', '20480'), ('--max-context', '262144'), ('--spec', '4')):
        require(args.count(flag) == 1 and args[args.index(flag) + 1] == value, 'unexpected DFlash2 geometry: ' + flag)
    require('--no-token-graph' in args, 'disable token graphs in both qualification arms')
    args[args.index('--kv-resident') + 1] = '12288'
    prompt = request_ids(Path(base['configuration']['tokenizer']))
    require(prompt['prompt_tokens'] == 82 and prompt['generated'] == 32 and prompt['thinking'],
            'require the original short thinking prompt on both arms')
    binary = native['binaries']['strata']
    arms, environments = {}, {}
    for arm in ORDER:
        root = ROOT / arm
        env = native_environment(base, {k: v.replace(prior['root'], str(root)) for k, v in original.items()})
        env.update({FLAG: str(int(arm == 'smaller')), 'STRATA_TRACE': '1', 'LD_DEBUG': 'libs',
                    'UR_ENABLE_LAYERS': 'UR_LAYER_PARAMETER_VALIDATION',
                    'UR_LOG_VALIDATION': f'level:warning;flush:warning;output:file,{root / "validation.log"}',
                    'TMPDIR': str(root / 'tmp'), 'XDG_CACHE_HOME': str(root / 'cache')})
        env.pop('UR_LOG_TRACING', None)
        environments[arm] = env
        arms[arm] = dict(command=[binary['path'], '--serve', *args], limits=device.LIMITS,
                         environment_sha256=bank.signature(env), expected_resident=RESIDENCY[arm])
    return dict(source_commit=revision, source_inputs=dict(files=len(pins), sha256=bank.signature(pins)),
                binary=binary, native_source_commit=native['native_source_commit'],
                native_build_sha256=bank.signature(build.builder.compact(native)),
                fixture_sha256=bank.signature(fixture), driver=base['driver'], boot=base['boot'],
                runtime_manifest=runtime, prompt=prompt, plan=PLAN, cases=arms), environments, base


def save(row):
    bank.stage.write(ROOT / 'record.json', row)
    records = bank.previous.read(bank.RESULT)
    records[KEY] = row
    bank.stage.write(bank.RESULT, records)


def run(row, base, arm, env):
    root, case = ROOT / arm, row['cases'][arm]
    require(not (root / 'ownership.json').exists() and bank.sha(row['binary']['path']) == row['binary']['sha256'],
            'require a fresh owner and the exact committed executable')
    cursor, = [line.removeprefix('-- cursor: ') for line in subprocess.check_output(
        ['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'], text=True, timeout=15).splitlines()
        if line.startswith('-- cursor: ')]
    owner = device.owner_module.Owner(root / 'owned', lambda: bank.stage.write(
        root / 'ownership.json', dict(active=bool(owner.active), commands=owner.commands)))
    outcome = dict(host_probe_accepted=False)

    def interact(io, _entry):
        info = {}
        while (line := io.line(600)).startswith('INFO '):
            info.update(field.split('=', 1) for field in line.split()[1:])
        expected = dict(device.INFO, kv_resident=case['expected_resident'], expert_slots='1256')
        require(line == 'READY 262144 stop' and all(info.get(k) == v for k, v in expected.items()),
                'inference did not admit the requested K8V8 layout and expert placement')
        outcome['info'] = {k: int(info[k]) for k in ('kv_resident', 'expert_slots', 'vram_free_mib')}
        prompt = row['prompt']
        require(sha256(wire(prompt['ids'], prompt['generated'])).hexdigest() == prompt['wire_sha256'],
                'the committed request bytes changed')
        outcome['request'] = device.request(io, prompt['ids'], prompt['generated'])
        io.send(b'QUIT\n')
        io.exit(90)

    try:
        entry, _, err = owner.run(arm, case['command'], env, bank.P, interaction=interact, **case['limits'])
        outcome['native_exit_code'] = entry['exit_code']
        require(device.owner_module.closed(entry) and entry['exit_code'] == 0, 'native teardown failed')
        text, warnings = err.read_text(), root / 'validation.log'
        proof = validation.preload_evidence(text, entry['pid'])
        require(proof['loader'] == base['native_validation_probe']['loader']['path']
                and (not warnings.exists() or warnings.stat().st_size == 0)
                and not re.search(r'(?m)^strata mtp: .*loaded|teardown uncertain|OVERFLOW', text),
                'unexpected drafter, runtime validation or KV overflow')
        bank.device.diagnostics.diagnostics(text, entry['pid'])
        profiles = base['validated_dflash2_args']
        check_loader(text, profiles[profiles.index('--expert-profile') + 1], per_layer=True)
        request = outcome['request']
        require(text.count('strata DFlash2: eager, ') == 1 and
                text.count('strata prefill policy: requested=throughput route=cache-window') == 1
                and request['prompt'] == 82 and request['generated'] == 32 and request['accepted'] > 0,
                'expected the short prefill route and actual DFlash2 draft work')
        (hit, lookups, mib), = KV_STATS.findall(text)
        require(int(lookups) > 0, 'no actual streamed KV lookup')
        outcome.update(validation=proof, kv=dict(hit_percent=float(hit), lookups=int(lookups),
                       requested_mib=float(mib)),
                       providers=bank.device.loaded_providers(text, dict(base, environment=env)))
        if arm == 'smaller':
            standard = row['outcomes']['standard']
            require(request == standard['request'] and outcome['kv']['lookups'] == standard['kv']['lookups'],
                    'exact short-request outputs, draft counts or lookups differ')
            row['free_vram_delta_mib'] = outcome['info']['vram_free_mib'] - standard['info']['vram_free_mib']
        outcome['host_probe_accepted'] = True
    except Exception as error:
        outcome['error'] = repr(error)
    finally:
        validation.finish(outcome, owner, cursor, row['boot'])
        outcome['passed'] &= outcome.get('driver_after') == row['driver']
        row['outcomes'][arm] = outcome
        complete = outcome['passed'] and arm == ORDER[-1]
        row.update(stage='closed' if complete else 'running' if outcome['passed'] else 'failed',
                   complete=complete, passed=complete, ownership_closed=outcome['ownership_closed'])
        save(row)
    require(outcome['passed'], outcome.get('error', 'small KV runtime or ownership check failed'))


def main(action):
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('prepare', *ORDER),
            'use the pinned Python and enter one admission stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build.builder.guards.no_model_owners([])
        if action == 'prepare':
            require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'one fresh bounded cohort')
            row, _, _ = inputs(validation.git('rev-parse', 'HEAD').decode().strip())
            for arm in ORDER:
                for name in ('tmp', 'cache'):
                    (ROOT / arm / name).mkdir(mode=0o700, parents=True)
            save(dict(row, stage='prepared', complete=False, passed=False, ownership_closed=True, outcomes={}))
        else:
            row = bank.previous.read(ROOT / 'record.json')
            frozen, env, base = inputs(row['source_commit'])
            require(row == validation.committed(bank.RESULT, (KEY,)) and all(row[k] == v for k, v in frozen.items())
                    and row['ownership_closed'] and row['stage'] in ('prepared', 'running')
                    and tuple(row['outcomes']) == ORDER[:ORDER.index(action)], 'commit the exact preceding stage')
            run(row, base, action, env[action])


if __name__ == '__main__':
    main(*sys.argv[1:])
