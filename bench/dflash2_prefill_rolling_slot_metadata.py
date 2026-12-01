"""Admit a B570 copy-only queue without enqueueing any application work."""

import fcntl
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_rolling_slot_build as build
import engine_once


bank, basis, require = build.bank, build.basis, build.require
P, B, RESULT, supervision = build.P, build.B, build.RESULT, build.supervision
validation = basis.validation
guards = bank.builder.guards
THIS = Path(__file__).resolve().relative_to(P).as_posix()
KEY = 'prefill_rolling_slot_metadata_v1'
ROOT = B / KEY.replace('_', '-')
BUDGET = dict(wall=45, cpu=45, rss_cap=2 << 30, text_cap=2 << 20,
              file_cap=2 << 20, total_cap=16 << 20)
BOOT = Path('/proc/sys/kernel/random/boot_id')
SYCL = '/opt/intel/oneapi/compiler/2026.2/lib/libsycl.so.9.0.0'
NEO = '/usr/lib/x86_64-linux-gnu/libze_intel_gpu.so.1.17.39758'
SAFETY = dict(NEOReadDebugKeys='1', EnableDirectSubmission='0',
              UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD='1', ZES_ENABLE_SYSMAN='0',
              STRATA_SYCL_PREFILL_SAME_QUEUE='1', STRATA_SYCL_VERIFY_NATIVE_CAPTURE='0')
RUNTIME_KEYS = ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH', 'ONEAPI_DEVICE_SELECTOR',
                'UR_ADAPTERS_FORCE_LOAD', 'SYCL_CACHE_PERSISTENT', *SAFETY)
SUMMARY = re.compile(r'rolling slot metadata PASS compute_group=0 compute_index=0 '
                     r'stock_group=(\d+) stock_index=(\d+) explicit_copy_group=1 explicit_copy_index=0 '
                     r'application_enqueues=0')


def plan(revision):
    receipt = validation.committed(RESULT, (build.KEY,))
    require(receipt == bank.previous.read(build.ROOT / 'record.json') and
            receipt['stage'] == 'built' and receipt['passed'] and receipt['complete'] and
            receipt['ownership_closed'] and not receipt['active'], 'commit the exact closed fixture build')
    require(build.source_inputs(receipt['source_commit']) == receipt['source_inputs'], 'fixture source changed')
    actual = bank.previous.read(build.ROOT / 'actual-inputs.json')
    require(bank.signature(actual) == receipt['actual_inputs_sha256'] and
            len(actual) == receipt['actual_inputs_count'] and
            all(bank.sha(path) == sha for path, sha in (actual | receipt['objects']).items()),
            'fixture compiler input or object changed')
    binary = receipt['binary']
    require(bank.sha(binary['path']) == binary['sha256'] and
            Path(binary['path']).stat().st_size == binary['bytes'], 'fixture executable changed')
    sources = {}
    for name, original in bank.stage.source.blobs(P, revision, (THIS, 'tools/sycl/engine_once.py',
                                                               'tools/sycl/ur_validation.py')):
        require((P / name).read_bytes() == original, 'commit exact metadata input: ' + name)
        sources[name] = bank.sha(P / name)

    speed = validation.committed(bank.RESULT, (build.TIMING_KEY,))
    current = bank.previous.read(B / build.TIMING_KEY.replace('_', '-') / 'record.json')
    template = current['environment_template']
    require(bank.signature(template) == speed['environment_template_sha256'] and
            all(template[name] == value for name, value in SAFETY.items()), 'qualified GPU environment changed')
    require(guards.driver_guard() == speed['driver'] and BOOT.read_text().strip() == speed['boot'],
            'current Xe boot/driver differs')
    manifest = speed['runtime_manifest']
    require(manifest == receipt['runtime_manifest'] and bank.sha(manifest['path']) == manifest['sha256'],
            'runtime inventory differs from the build')
    providers = bank.previous.read(Path(manifest['path']))
    probe = speed['native_validation_probe']
    required = {str(Path(p).resolve()) for p in (SYCL, NEO, build.L0, template['UR_ADAPTERS_FORCE_LOAD'],
                                                 probe['library']['path'], probe['loader']['path'])}
    providers[str(Path(probe['library']['path']).resolve())] = probe['library']['sha256']
    require(required <= providers.keys() and all(bank.sha(p) == providers[p] for p in required),
            'current provider bytes differ')

    parent = {name: template[name] for name in RUNTIME_KEYS}
    parent.update(TMPDIR=str(ROOT / 'tmp'), XDG_CACHE_HOME=str(ROOT / 'cache'), CUDA_MODULE_LOADING='EAGER',
                  LD_DEBUG='libs', UR_ENABLE_LAYERS='UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION',
                  UR_LOG_TRACING='level:info;flush:info;output:file,' + str(ROOT / 'ur.trace'),
                  UR_LOG_VALIDATION='level:warning;flush:warning;output:file,' + str(ROOT / 'validation.log'))
    env = engine_once.native_environment({'native_validation_probe': probe}, parent)
    row = dict(source_commit=revision, sources=sources, native_source_commit=receipt['native_source_commit'],
               fixture_build_sha256=bank.signature(receipt), binary=binary, runtime_manifest=manifest,
               environment=env, boot=speed['boot'], driver=speed['driver'], probe=probe,
               command=[binary['path'], 'metadata'], expected_providers=sorted(required), budgets=BUDGET,
               scope='One owned process with the wrapped immediate copy-only list and zero application enqueues.')
    return row, providers


def save(row):
    bank.stage.write(ROOT / 'record.json', row)
    result = bank.previous.read(RESULT)
    result[KEY] = row
    bank.stage.write(RESULT, result)


def prepare():
    require(not ROOT.exists() and KEY not in validation.committed(RESULT), 'fresh metadata gate required')
    revision = validation.git('rev-parse', 'HEAD').decode().strip()
    row, _ = plan(revision)
    ROOT.mkdir(mode=0o700)
    for name in ('tmp', 'cache'):
        (ROOT / name).mkdir(mode=0o700)
    save(dict(row, stage='prepared', active=False, passed=False, complete=False, ownership_closed=True))


def run():
    row = bank.previous.read(ROOT / 'record.json')
    planned, allowed = plan(row['source_commit'])
    require(row['stage'] == 'prepared' and row == validation.committed(RESULT, (KEY,)) and
            all(row[key] == value for key, value in planned.items()), 'commit the exact metadata gate before execution')
    require(not (ROOT / 'ownership.json').exists(), 'one metadata attempt per plan')
    text = subprocess.check_output(['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'],
                                   timeout=15, text=True)
    cursor, = re.findall(r'^-- cursor: (.+)$', text, re.M)
    owner = supervision.Owner(ROOT / 'owned', lambda: bank.stage.write(ROOT / 'ownership.json', owner.commands))
    row['active'] = True
    save(row)
    try:
        result, out, err = owner.run('metadata', row['command'], row['environment'], P, **BUDGET)
        require(supervision.closed(result) and result['exit_code'] == 0, 'copy-only metadata process failed')
        line = SUMMARY.fullmatch(out.read_text().strip())
        require(line, 'missing exact stock and explicit queue receipt')
        stderr = err.read_text()
        proof = validation.preload_evidence(stderr, result['pid'])
        require(Path(proof['loader']).resolve() == Path(row['probe']['loader']['path']).resolve(),
                'actual pre-main loader differs')
        initialized = {str(Path(name.strip()).resolve()) for name in
                       re.findall(r'^\s*\d+:\s+calling init:\s*(/[^\n]+)$', stderr, re.M)}
        require(set(row['expected_providers']) <= initialized and
                all(bank.sha(p) == allowed.get(p) for p in initialized), 'actual initialized provider differs')
        trace = (ROOT / 'ur.trace').read_text()
        warnings = ROOT / 'validation.log'
        require('urQueueCreateWithNativeHandle' in trace and 'urEnqueue' not in trace and
                (not warnings.exists() or not warnings.read_bytes().strip()), 'metadata trace or validation differs')
        require(bank.sha(row['binary']['path']) == row['binary']['sha256'], 'fixture executable changed during run')
        row.update(host_probe_accepted=True, native_exit_code=result['exit_code'], stock_group=int(line[1]),
                   stock_index=int(line[2]), compute_group=0, explicit_copy_group=1, application_enqueues=0,
                   initialized_providers=len(initialized), preload=proof)
    except BaseException as error:
        row['error'] = str(error)
    finally:
        validation.finish(row, owner, cursor, row['boot'])
        row['active'] = False
        row['passed'] = bool(row['passed'] and row.get('driver_after') == row['driver'])
        row['complete'] = row['passed']
        row['stage'] = 'closed' if row['passed'] else 'failed'
        save(row)
    print(f"rolling-slot metadata {row['stage']}", flush=True)
    return int(not row['passed'])


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', 'run'),
            'use the pinned Python and a declared metadata stage')
    with (B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guards.no_model_owners([])
        if action == 'prepare':
            prepare()
        else:
            raise SystemExit(run())
