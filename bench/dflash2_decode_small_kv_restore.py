"""Check live DFlash2 restoration with both resident KV pool sizes."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_decode_small_kv_context as physical
import dflash2_prefill_ple_prefix_restore as reference

bank, basis, require = physical.bank, physical.basis, physical.require
build, admission, timing = physical.build, physical.admission, physical.timing
THIS = str(Path(__file__).resolve().relative_to(bank.P))
KEY = 'dflash2_decode_small_kv_restore_v1'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('host', *admission.ORDER)
REFERENCE_COMMIT = 'fc88fa0b3'
PLAN = dict(order=list(ORDER), prefix=reference.restore.PREFIX, fresh_suffix=reference.restore.SUFFIX,
            scope='The measured direct-reader RESTORE at both resident sizes on the same rebuilt engine. '
                  'Keep 1256 experts and the same 24 GiB host floor.',
            gates='Match the RAM snapshot, active state, output IDs and absolute suffix KV work. '
                  'Require actual INFO placement and mode-16 Direct I/O on the restored suffix.',
            limits='Correctness and mode-16 admission. Measure long generation in an independent clean comparison.')


def archived():
    path = reference.ROOT / 'record.json'
    result = bank.previous.read(path)
    require(bank.sha(path) == '9e6185f5ec9df2621439cfc4745cef686e5c4826f92870c8aab585bf13039e32'
            and basis.compact(result) == bank.previous.historic(REFERENCE_COMMIT, reference.KEY)
            and timing.wait.retained.closed(result, 'closed') and result['outcomes']['direct']['passed'],
            'recover the checked V3 Direct I/O RESTORE')
    return result


def prerequisites():
    native, admission_proof = physical.qualified()
    old = archived()
    capacity = basis.validation.committed(bank.RESULT, (physical.KEY,))
    require(timing.wait.retained.closed(capacity, 'closed')
            and capacity['admission_sha256'] == bank.signature(admission_proof)
            and capacity['outcomes']['full-copy']['final_slot_consumed']
            and capacity['outcomes']['full-copy']['resident_kv_cells'] == 12288
            and old['native_source_commit'] == native['native_base_commit']
            and old['native_build_sha256'] == native['base_build_sha256']
            and old['binary'] == native['base_binary'],
            'require the same-build final slot and measured V3 RESTORE')
    seed_path = timing.SPEED_ROOT / 'record.json'
    seed = bank.previous.read(seed_path)
    require(bank.sha(seed_path) == old['timing_sha256']
            and all(seed[k] == old[k] for k in ('boot', 'driver', 'runtime_manifest', 'native_validation_probe',
                                               'model_assets', 'dflash2_assets', 'environment_template')),
            'recover the exact Direct I/O launch environment')
    baseline = dict(seed, binary=native['binaries']['strata'],
                    native_source_commit=native['native_source_commit'],
                    native_build_sha256=admission_proof['native_build_sha256'])
    return native, baseline, old['timing_sha256']


def command(peer, row):
    selected = reference.command(peer, row)
    expected = archived()['plans'][0]
    require(expected['name'] == 'direct' and selected[1:] == expected['command'][1:]
            and peer.input_plan(False) == expected['requests'], 'the original restore command or request changed')
    return physical.with_small_request(selected)


def environment(row, case):
    old_case = archived()['plans'][0]
    check = reference.environment(row, dict(case, name='direct', root=old_case['root']))
    require(bank.signature(check) == old_case['environment_sha256'],
            'retain the exact observed V3 safety and Direct I/O configuration')
    env = reference.environment(row, dict(case, name='direct'))
    require(admission.FLAG not in env and 'STRATA_KV_MAIN_OFF' not in env
            and env.get('STRATA_SYCL_DECODE_KV_COALESCED', '0') == '0',
            'require scalar streamed KV in both arms')
    return dict(env, **{admission.FLAG: str(int(case['name'] == 'smaller'))})


def inspect(peer, log, pid, arm, requests, row):
    result = reference.inspect(peer, log, pid, 'direct', requests, row)
    expected = archived()['outcomes']['direct']
    require(all(result[k] == expected[k] for k in ('restored_tokens', 'snapshot', 'requests', 'suffix_kv',
                                                   'record_window_chunks')),
            'the live RAM target state, suffix KV or output differs from the V3 control')
    require(not any('OVERFLOW' in line for line in log.splitlines() if line.startswith('strata serve: KV streaming:')),
            'the streamed KV pool overflowed after a conversation switch')
    return dict(result, resident_kv_cells=int(admission.RESIDENCY[arm]))


def native_info(arm):
    return dict(kv_resident=admission.RESIDENCY[arm])


if __name__ == '__main__':
    (action,) = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', *ORDER),
            'select one restore stage with the pinned interpreter')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        prepare, run = reference.restore.experiment(
            key=KEY, root=ROOT, order=ORDER, plan=PLAN, physical_key=physical.KEY, selector=admission.FLAG,
            prerequisites=prerequisites, launch_environment=environment, inspect_result=inspect,
            extra_sources=(THIS, physical.THIS, admission.THIS, build.THIS, reference.THIS, reference.horizon.THIS),
            launch_command=command, native_info=native_info,
        )
        prepare() if action == 'prepare' else run(action)
