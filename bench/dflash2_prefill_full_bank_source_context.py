"""Check full-context state and copied expert sources on the same candidate build."""

from array import array
import fcntl
import math
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_full_bank_source_build as build
import dflash2_primary_context as physical
from dflash2_qsa_prefix_aot_context import pin_reader

bank, basis, require = build.bank, build.basis, build.require
capacity, validation = physical.upload.capacity, basis.validation
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_full_bank_source_context_v1'
ROOT = bank.B / KEY.replace('_', '-')
TOKENS = ROOT / 'tokens-full.txt'
SOURCE = 'STRATA_SYCL_PREFILL_EXPERT_SOURCE_VIEW'
DUMP = 'STRATA_DUMP_FIRST_LOGITS'
ARMS = {'slab': '1', 'immutable': 'full'}
PLAN = dict(order=list(ARMS),
            scope='Same native diagnostic build and 262144 input tokens. Switch only the host expert source for the full bank.',
            gates='Match actual 512-slot placement, residuals, KV, DFlash2 tail and final checked slot. Require the same '
                  'finite FP32 vocabulary row from the first target-verifier step, with zero output.',
            limits='Physical correctness, no speed. Native cancellation, serving RESTORE and model comparisons follow.',
            stop='Stop on a changed build, runtime, source route, final-slot/row check, owner or Xe fault.')


def capture(name):
    return ROOT / name / 'first-logits.f32'


def inputs(revision, *, prepared):
    native = bank.previous.read(build.ROOT / 'record.json')
    require(native['stage'] == 'built' and native['complete'] and native['passed'] and native['ownership_closed']
            and not native['active'], 'complete the frozen candidate build first')
    build.context().check(native)
    ctx = physical.experiment()
    base = bank.previous.read(ctx.ROOT / 'record.json')
    committed = validation.committed(bank.RESULT, (physical.KEY,))
    control = base['outcomes']['full-copy']
    require(basis.compact(base) == committed and base['stage'] == 'closed' and base['complete'] and base['passed']
            and base['ownership_closed'] and not base['active'] and control['final_slot_consumed']
            and not control['fresh_faults'] and base['native_build_sha256'] == native['base_build_sha256'],
            'require the retained full-capacity input and environment')
    readers = (THIS, build.THIS, physical.THIS, 'bench/dflash2_qsa_prefix_aot_context.py')
    pinned = pin_reader(ctx.source_pins, readers)(revision)
    old, = (case for case in base['cases'] if case['name'] == 'full-copy')
    fixture = dict(path=str(TOKENS), sha256=old['fixture']['sha256'])
    raw = ctx.token_bytes(old['tokens'])
    require(bank.stage.hashed({'tokens': raw})['tokens'] == fixture['sha256'] and old['tokens'] == capacity.CAPACITY
            and old['outputs'] == 0 and not old['direct'], 'original exact physical input changed')
    if prepared:
        require(TOKENS.read_bytes() == raw, 'frozen physical token fixture changed')
    binary = native['binaries']['strata_full_context_diagnostic']
    command = [binary['path'], *[str(TOKENS) if a == old['fixture']['path'] else a for a in old['command'][1:]]]
    require(bank.signature(ctx.environment(base, old)) == old['environment_sha256'], 'original environment changed')
    cases, envs = {}, {}
    for name, selection in ARMS.items():
        root = ROOT / name
        env = ctx.environment(base, dict(old, root=str(root)))
        require(env[SOURCE] == '1' and DUMP not in env, 'unexpected original source selection or observer')
        env.update({SOURCE: selection, DUMP: str(capture(name))})
        cases[name] = dict(old, name=name, root=str(root), command=command, fixture=fixture,
                           environment_sha256=bank.signature(env))
        envs[name] = env
    common = [{k: v.replace(cases[name]['root'], '<process>') for k, v in env.items() if k != SOURCE}
              for name, env in envs.items()]
    require(common[0] == common[1], 'another environment variable changes')
    plan = dict(PLAN, source_commit=revision, sources_sha256=bank.signature(pinned), binary=binary,
                native_source_commit=native['native_source_commit'], native_build_sha256=bank.signature(bank.builder.compact(native)),
                prior_capacity_sha256=bank.signature(committed), vocabulary=base['vocab_size'],
                cases=cases, budgets=base['budgets'])
    return plan, base, envs, ctx, raw


def require_source(log, name):
    value = capacity.one(log,
        r'^strata prefill expert source: requested_view=(\d+) effective_view=(\d+) layers=(\d+) '
        r'owned_slab_bytes=(\d+) borrowed_layer_span_bytes=(\d+) host_copy=(\w+) .*$', 'full expert source')
    expected = ('1', '0', '0', '1363148800', '0', 'synchronous') if name == 'slab' else (
               '1', '1', '48', '0', '50292326400', 'eliminated')
    require(value == expected, 'full bank did not use the planned source')
    return dict(staging_bytes=int(value[3]), borrowed_payload_bytes=int(value[4]))


def finite_row(path, vocabulary):
    size = vocabulary * 4
    require(array('f').itemsize == 4 and sys.byteorder == 'little', 'expected little-endian FP32')
    with path.open('rb') as stream:
        raw = stream.read(size + 1)
    require(len(raw) == size, 'expected one complete vocabulary row')
    values = array('f')
    values.frombytes(raw)
    require(all(map(math.isfinite, values)), 'nonfinite first-verifier logits')
    return bank.stage.hashed({'row': raw})['row']


def inspect(stdout, stderr, plan, base, case, pid):
    result = capacity.evidence(stdout, stderr, base, case, pid)
    ref = base['outcomes']['full-copy']
    fields = ('batched_rows', 'generated_ids', 'output_ids_sha256', 'final_slot_consumed', 'gpu_rows',
              'host_rows', 'bank_bytes', 'window', 'store')
    require(all(result[k] == ref[k] for k in fields)
            and not re.search(r'STRATA_DUMP_FIRST_LOGITS:|^strata mtp: .*loaded|^strata prefill layer sweep:', stderr, re.M),
            'ordinary model route, output extent, or verifier readback changed')
    taps, vram = map(int, capacity.one(stderr,
        r'^strata DFlash2: eager, prompt_tail_rows=(\d+) cold_prefix=0 vram_bytes=(\d+)$', 'DFlash2 tail'))
    require(taps == ref['dflash2_tail_rows'] and vram == ref['dflash2_vram_bytes'], 'DFlash2 handoff changed')
    kv = physical.verify_kv(stderr, result['batched_rows'], ref['kv_stage'])
    return dict({k: result[k] for k in fields}, kv=kv, source=require_source(stderr, case['name']),
                logits_sha256=finite_row(capture(case['name']), plan['vocabulary']), validation=result['validation'])


def save(row):
    bank.stage.write(ROOT / 'record.json', row)
    table = bank.previous.read(bank.RESULT)
    table[KEY] = row
    bank.stage.write(bank.RESULT, table)


def prepare():
    require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'inspect the prior attempt')
    revision = validation.git('rev-parse', 'HEAD').decode().strip()
    plan, _, _, _, raw = inputs(revision, prepared=False)
    ROOT.mkdir(mode=0o700)
    TOKENS.write_bytes(raw)
    for name in ARMS:
        for part in ('tmp', 'cache'):
            (ROOT / name / part).mkdir(mode=0o700, parents=True)
    save(dict(plan=plan, stage='prepared', outcomes={}, complete=False, passed=False, active=False,
              ownership_closed=True, speed_eligible=False))


def run(name):
    row = bank.previous.read(ROOT / 'record.json')
    prior = tuple(ARMS)[:list(ARMS).index(name)]
    require(row == validation.committed(bank.RESULT, (KEY,)) and row['stage'] in ('prepared', 'running')
            and not row['active'] and row['ownership_closed'] and tuple(row['outcomes']) == prior
            and all(x['passed'] for x in row['outcomes'].values()), 'commit the plan and earlier proof')
    plan, base, envs, _, _ = inputs(row['source_commit'], prepared=True)
    require(all(row[key] == value for key, value in plan.items()), 'frozen capacity inputs changed')
    if prior:
        require(finite_row(capture('slab'), plan['vocabulary']) == row['outcomes']['slab']['logits_sha256'],
                'pinned baseline logits changed')
    root = ROOT / name
    require(not (root / 'execution.json').exists() and not capture(name).exists(), 'inspect previous owned run')
    cursor, = (line.removeprefix('-- cursor: ') for line in subprocess.check_output(
        ['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'], text=True, timeout=15).splitlines()
        if line.startswith('-- cursor: '))
    outcome = dict(complete=False, host_probe_accepted=False)
    owner = capacity.owner_module.Owner(root / 'owned', lambda: bank.stage.write(
        root / 'execution.json', dict(active=bool(owner.active), commands=owner.commands, outcome=outcome)))
    case = plan['cases'][name]
    try:
        entry, out, err = owner.run(name, case['command'], envs[name], bank.P, wall=case['wall'], **plan['budgets'])
        outcome['native_exit_code'] = entry['exit_code']
        require(capacity.owner_module.closed(entry) and entry['exit_code'] == 0, 'native exit or ownership failure')
        outcome.update(inspect(out.read_text(), err.read_text(), plan, base, case, entry['pid']))
        require(inputs(plan['source_commit'], prepared=True)[0] == plan, 'frozen inputs changed during execution')
        if name == 'immutable':
            require(outcome['logits_sha256'] == row['outcomes']['slab']['logits_sha256'],
                    'source-only change altered the final-slot target distribution')
            basis.comparison.shared.models.model_pins(base['configuration'], base['model_assets'], full=True)
        outcome.update(complete=True, host_probe_accepted=True)
    except BaseException as error:
        outcome['error'] = repr(error)
    finally:
        validation.finish(outcome, owner, cursor, base['boot'])
        passed = outcome['passed'] = outcome['passed'] and outcome.get('driver_after') == base['driver']
        row['outcomes'][name] = outcome
        done = passed and name == 'immutable'
        row.update(stage='closed' if done else 'running' if passed else 'failed', complete=done,
                   passed=done, active=bool(owner.active), ownership_closed=outcome['ownership_closed'])
        owner.persist()
        save(row)
    require(passed, outcome.get('error') or 'inspect the full-bank capacity outcome')
    print(name, 'checked full physical capacity', outcome['logits_sha256'], flush=True)


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(action in ('prepare', *ARMS) and sys.executable == basis.reference.model.PYTHON,
            'use the pinned interpreter and one physical test stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        prepare() if action == 'prepare' else run(action)
