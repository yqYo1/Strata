"""Qualify the same-build GPU allocation-footprint observer before using a model."""

import fcntl
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_mode16_warmup_memory as warmup
import dflash2_prefill_warmup_footprint_build as native
import engine_once


bank, basis, require = native.bank, native.basis, native.require
guards, owner = bank.builder.guards, bank.builder.ownership
KEY = 'dflash2_prefill_warmup_footprint_device_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
BOOT = Path('/proc/sys/kernel/random/boot_id')
SOURCES = (THIS, warmup.THIS, native.THIS, 'tools/sycl/engine_once.py',
           'tools/sycl/measurement_guards.py', 'tools/sycl/measurement_owner.py',
           'tools/sycl/ur_validation.py', 'tools/sycl/qsa_cached_subgroup.py')
SAFETY = dict(ONEAPI_DEVICE_SELECTOR='level_zero:gpu', UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD='1',
              EnableDirectSubmission='0', NEOReadDebugKeys='1', SYCL_CACHE_PERSISTENT='0',
              STRATA_SYCL_PREFILL_SAME_QUEUE='1', STRATA_SYCL_VERIFY_NATIVE_CAPTURE='0',
              ZES_ENABLE_SYSMAN='0')
ENV_KEYS = ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH', 'MKLROOT',
            'UR_ADAPTERS_FORCE_LOAD', 'ZE_ENABLE_ALT_DRIVERS', 'CUDA_MODULE_LOADING',
            'UR_LOG_LOADER', 'UR_LOG_LEVEL_ZERO', *SAFETY)
LIMITS = dict(wall=90, cpu=120, rss_cap=4 << 30, text_cap=4 << 20,
              file_cap=4 << 20, total_cap=16 << 20)


def build_reference():
    value = bank.previous.read(native.ROOT / 'record.json')
    require(native.parent.overlay.reference.closed(value, 'built'), 'complete the coherent observer build first')
    native.context().check(value)
    return value


def reference(build):
    old = bank.previous.read(warmup.ROOT / 'record.json')
    result = basis.validation.committed(bank.RESULT, (warmup.KEY,))
    require(basis.compact(old) == result and bank.signature(result) == build['warmup_result_sha256']
            and old['driver'] == build['driver'] == guards.driver_guard()
            and old['boot'] == BOOT.read_text().strip()
            and old['native_validation_probe'] == build['native_validation_probe'],
            'the measured warmup or qualified platform changed')
    return old


def launch_inputs():
    build = build_reference()
    old = reference(build)
    runtime = old['runtime_manifest']
    providers = bank.previous.read(Path(runtime['path']))
    require(bank.sha(runtime['path']) == runtime['sha256'] and len(providers) == runtime['files']
            and all(bank.sha(path) == digest for path, digest in providers.items()), 'runtime providers changed')
    env = {k: old['environment_template'][k] for k in ENV_KEYS}
    require(all(env[k] == v for k, v in SAFETY.items()), 'startup safety settings changed')
    env.update(TMPDIR=str(ROOT / 'tmp'), XDG_CACHE_HOME=str(ROOT / 'cache'), LD_DEBUG='libs',
               UR_ENABLE_LAYERS='UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION',
               UR_LOG_TRACING='level:info;flush:info;output:stderr',
               UR_LOG_VALIDATION='level:warning;flush:warning;output:file,' + str(ROOT / 'validation.log'))
    env = engine_once.native_environment(old, env)
    fixture = build['binaries']['sycl_dflash2_test']
    return dict(build_sha256=bank.signature(bank.builder.compact(build)), runtime_manifest=runtime,
                boot=old['boot'], driver=old['driver'], fixture=fixture,
                probe=old['native_validation_probe'], argv=[fixture['path'], '--allocation-footprint'],
                environment_sha256=bank.signature(env), budgets=LIMITS), env, providers


def save(row):
    bank.stage.write(ROOT / 'record.json', row)
    result = bank.previous.read(bank.RESULT)
    result[KEY] = row
    bank.stage.write(bank.RESULT, result)


def prepare():
    require(not ROOT.exists() and KEY not in basis.validation.committed(bank.RESULT), 'inspect prior fixture state')
    plan, _, _ = launch_inputs()
    pin = bank.stage.source.pin(bank.P, SOURCES)
    for child in ('tmp', 'cache'):
        (ROOT / child).mkdir(parents=True, mode=0o700)
    save(dict(plan=plan, source=pin, stage='prepared', active=False, ownership_closed=True, passed=False,
              scope='Verify device byte count before, during and after ownership of a moved 3,072-byte allocation. '
                    'The concurrent host allocation must be excluded. Require traced alloc/free, quiet validation, '
                    'normal ownership closure and a clean driver window before warming a model.'))


def verify_trace(log, pid, plan, env, providers):
    proof = basis.validation.preload_evidence(log, pid)
    require(Path(proof['loader']).resolve() == Path(plan['probe']['loader']['path']).resolve(),
            'allocation fixture used a different loader')
    bank.device.diagnostics.diagnostics(log, pid)
    loaded = {str(Path(p).resolve()) for p in
              re.findall(r'^\s*\d+:\s+calling init:\s*(/[^\n]+)$', log, re.M)}
    allowed = {str(Path(p).resolve()): h for p, h in providers.items()}
    probe = plan['probe']['library']
    allowed[str(Path(probe['path']).resolve())] = probe['sha256']
    required = {str(Path(p).resolve()) for p in
                (proof['loader'], probe['path'], env['UR_ADAPTERS_FORCE_LOAD'], env['ZE_ENABLE_ALT_DRIVERS'])}
    require(required <= loaded <= allowed.keys() and any('libsycl.so' in p for p in loaded)
            and all(bank.sha(p) == allowed[p] for p in loaded), 'allocation fixture provider mismatch')
    calls = ('urUSMHostAlloc', 'urUSMDeviceAlloc', 'urUSMFree')
    allocations = {name: len(re.findall(r'^\s*<--- ' + name + r'\(.* -> UR_RESULT_SUCCESS;$', log, re.M))
                   for name in calls}
    require(allocations[calls[0]] > 0 and allocations[calls[1]] > 0 and allocations[calls[2]] >= 2,
            'missing successful traced host/device allocation or releases')
    return dict(validation=proof, traced_calls=allocations, initialized_providers=len(loaded))


def run():
    row = bank.previous.read(ROOT / 'record.json')
    require(row == basis.validation.committed(bank.RESULT, (KEY,)) and row['stage'] == 'prepared'
            and not row['active'] and row['ownership_closed'] and not (ROOT / 'ownership.json').exists(),
            'commit the fresh allocation fixture plan')
    pin = row['source']
    hashes = pin['source_sha256']
    require(set(hashes) == set(SOURCES) and bank.stage.hashed(dict(
                bank.stage.source.blobs(bank.P, pin['revision'], hashes))) == hashes
            and all(bank.sha(bank.P / path) == h for path, h in hashes.items()), 'allocation fixture source changed')
    plan, env, providers = launch_inputs()
    require(plan == row['plan'], 'allocation fixture inputs changed')
    cursor, = [line.removeprefix('-- cursor: ') for line in subprocess.check_output(
        ['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'],
        text=True, timeout=15).splitlines() if line.startswith('-- cursor: ')]
    proc = owner.Owner(ROOT / 'owned', lambda: bank.stage.write(
        ROOT / 'ownership.json', dict(active=bool(proc.active), commands=proc.commands)))
    outcome = dict(host_probe_accepted=False)
    try:
        entry, out, err = proc.run('allocation-footprint', plan['argv'], env, bank.P, **LIMITS)
        outcome['exit_code'] = entry.get('exit_code')
        require(owner.closed(entry) and entry['exit_code'] == 0
                and out.read_text().strip() == 'dflash2 allocation footprint PASS',
                'allocation fixture exit or result changed')
        layer = ROOT / 'validation.log'
        require(not layer.exists() or layer.stat().st_size == 0, 'allocation fixture validation output')
        outcome.update(verify_trace(err.read_text(), entry['pid'], plan, env, providers))
        outcome['host_probe_accepted'] = True
    except BaseException as error:
        outcome['error'] = repr(error)
    finally:
        basis.validation.finish(outcome, proc, cursor, row['plan']['boot'])
        passed = outcome['passed'] and outcome.get('driver_after') == plan['driver']
        row.update(stage='closed' if passed else 'failed', passed=passed,
                   active=bool(proc.active), ownership_closed=outcome['ownership_closed'], outcome=outcome)
        save(row)
    require(passed, outcome.get('error', 'allocation validation, driver or ownership failed'))
    print('DFlash2 allocation-footprint fixture passed with normal retirement and no fresh Xe faults.', flush=True)


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', 'run'),
            'use the pinned Python and select prepare or run')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guards.no_model_owners([])
        {'prepare': prepare, 'run': run}[action]()
