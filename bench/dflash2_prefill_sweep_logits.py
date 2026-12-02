"""Separate DFlash2 prefill sweep scheduling and MoE mode at the final slot."""

from array import array
import fcntl
from heapq import nsmallest
import math
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_sweep_context as sweep

bank, basis, require, trace = sweep.bank, sweep.basis, sweep.require, sweep.trace
validation = basis.validation
capacity = sweep.physical.upload.capacity
owner_module = capacity.owner_module
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_sweep_logits_v1'
ROOT = bank.B / KEY.replace('_', '-')
MODE = 'STRATA_SYCL_PREFILL_MOE_WINDOW'
DUMP = 'STRATA_DUMP_FIRST_LOGITS'
ARMS = {'ordinary-mode2': (False, 2), 'split-mode2': (True, 2), 'split-mode10': (True, 10)}
WINDOW = (r'^strata MoE window configuration: requested_mode=(\d+) effective_mode=(\d+) '
          r'maximum_rows=(\d+) mixed_fp16_bytes=(\d+)$')
BANK = (r'^strata MoE expert bank: requested_slots=(\d+) effective_slots=(\d+) staged=([01]) '
        r'host_slab_bytes=(\d+) device_bytes=(\d+) residual_gpu_rows=(\d+) allocation_limit_bytes=(\d+) '
        r'general_map=private_scratch_never_published$')
STORE = (r'^strata prefill attention bank: requested=(\d+) pieces=(\d+) direct=(\d+) '
         r'requested_D2D_bytes=(\d+)$')
PLAN = dict(scope='Three fresh standalone processes on the same physical diagnostic build and token fixture.',
            order=list(ARMS), contrasts='A/B changes only the split selector. B/C changes only the requested MoE mode.',
            bridges='Compare placement, work and tap digests against the original ordinary and split physical runs.',
            stop='Stop on unexpected dispatch, coverage, ownership, runtime, new Xe fault or invalid logit row.',
            interpretation='Record numerical differences and prior-run bridges. No speed or task-quality gate.')


def vector_path(name):
    return ROOT / name / 'first-logits.f32'


def read_logits(path, vocabulary):
    require(sys.byteorder == 'little' and array('f').itemsize == 4 and vocabulary > 1, 'expected little-endian FP32')
    size = vocabulary * 4
    with path.open('rb') as stream:
        raw = stream.read(size + 1)
    require(len(raw) == size, 'expected exactly one complete vocabulary row')
    values = array('f')
    values.frombytes(raw)
    require(all(map(math.isfinite, values)), 'nonfinite first-verifier logit')
    return values, bank.stage.hashed({'row': raw})['row']


def compare_logits(left, right):
    require(len(left) == len(right) >= 2, 'vocabulary size differs')
    count = len(left)
    mean = math.fsum(a - b for a, b in zip(left, right, strict=True)) / count
    rmse = math.sqrt(math.fsum((a - b - mean)**2 for a, b in zip(left, right, strict=True)) / count)
    top_left = nsmallest(16, range(count), key=lambda i: (-left[i], i))
    top_right = nsmallest(16, range(count), key=lambda i: (-right[i], i))
    l_best, r_best = top_left[0], top_right[0]
    exp_left = [math.exp(a - left[l_best]) for a in left]
    exp_right = [math.exp(b - right[r_best]) for b in right]
    left_sum, right_sum = math.fsum(exp_left), math.fsum(exp_right)
    tv = math.fsum(abs(a / left_sum - b / right_sum) for a, b in zip(exp_left, exp_right, strict=True)) / 2
    return dict(centered_rmse=rmse, max_abs=max(abs(a - b) for a, b in zip(left, right, strict=True)),
                top1=[l_best, r_best],
                left_top1_rank_in_right=1 + sum((-b, i) < (-right[l_best], l_best) for i, b in enumerate(right)),
                right_top1_rank_in_left=1 + sum((-a, i) < (-left[r_best], r_best) for i, a in enumerate(left)),
                top16_overlap=len(set(top_left) & set(top_right)), softmax_total_variation=tv)


def inputs(revision):
    ctx = sweep.experiment()
    base = bank.previous.read(ctx.ROOT / 'record.json')
    require(base['stage'] == 'closed' and base['complete'] and base['passed'] and not base['active']
            and base['ownership_closed'], 'complete the physical controls first')
    ctx.current(base)
    source_pins = sweep.adapters.pin_reader(ctx.source_pins, (THIS,))(revision)
    arms, environments, controls = {}, {}, {}
    for name, (split, mode) in ARMS.items():
        control = 'full-split' if split else 'full-copy'
        original, = (case for case in base['cases'] if case['name'] == control)
        old_env = ctx.environment(base, original)
        require(bank.signature(old_env) == original['environment_sha256'] and original['outputs'] == 0
                and original['tokens'] == trace.taps.CAPACITY and not original['direct']
                and old_env[MODE] == '10' and old_env[sweep.AUDIT] == '1'
                and old_env[sweep.SELECTOR] == str(int(split)), 'physical route or command changed')
        root = ROOT / name
        env = ctx.environment(base, dict(original, root=str(root)))
        require(DUMP not in env and 'STRATA_SYCL_VERIFY_LOGITS' not in env and all(env[k] == '0' for k in (
            'STRATA_SYCL_CACHE_SCRATCH_LEASE', 'STRATA_SYCL_PREFILL_MIXED_SCRATCH',
            'STRATA_SYCL_PREFILL_MOE_SPLIT_ACCUMULATOR')), 'standalone observer or scratch policy changed')
        env.update({MODE: str(mode), DUMP: str(vector_path(name))})
        environments[name] = env
        arms[name] = dict(command=original['command'], wall=original['wall'], fixture=original['fixture'],
                          environment_sha256=bank.signature(env), split=split, mode=mode)
        controls[name] = base['outcomes'][control]
    a, b, c = ARMS
    require(arms[a]['command'] == arms[b]['command'] == arms[c]['command'], 'commands differ between arms')
    normal = {name: {k: v.replace(str(ROOT / name), '<arm>') for k, v in env.items()}
              for name, env in environments.items()}
    for left, right, flag in ((a, b, sweep.SELECTOR), (b, c, MODE)):
        x, y = normal[left], normal[right]
        require(x.keys() == y.keys() and {k for k in x if x[k] != y[k]} == {flag}, 'unexpected arm differences')
    plan = dict(PLAN, source_commit=revision, sources_sha256=bank.signature(source_pins),
                physical_sha256=bank.signature(basis.compact(base)), native_source_commit=base['native_source_commit'],
                native_build_sha256=base['native_build_sha256'], binary=base['binary'], budgets=base['budgets'],
                vocabulary=base['vocab_size'], arms=arms)
    return plan, base, environments, controls


def evidence(stdout, stderr, pid, base, case, control):
    proof = validation.preload_evidence(stderr, pid)
    require(proof['loader'] == base['native_validation_probe']['loader']['path']
            and not re.search(r'UR_RESULT_ERROR_|ZE_RESULT_ERROR_|terminate called|teardown uncertain|'
                              r'cleanup failed|strata mtp: draft layer loaded|STRATA_DUMP_FIRST_LOGITS:', stderr),
            'unexpected runtime, drafter or logit capture')
    split, mode = case['split'], case['mode']
    actual = trace.full_context_trace(stdout, stderr, split=split)
    frames = re.split(r'(?m)(?=^strata prefill layer sweep:)', stderr)[1:] if split else [stderr]
    old = control['sweep_trace']
    geometries, windows, kv_stages = [], [], []
    for frame, placement in zip(frames, actual['passes'], strict=True):
        rows, gpu = placement['rows'], placement['gpu_rows']
        require((gpu == rows if split else 0 < gpu < rows), 'unexpected residual placement')
        window = tuple(map(int, capacity.one(frame, WINDOW, 'MoE window')))
        maximum = 16384 if mode == 2 else min(81920, gpu)
        mixed = 0 if mode == 2 else maximum * trace.taps.WIDTH * 2
        require(window == (mode, mode, maximum, mixed), 'unexpected requested or effective MoE window')
        requested, slots, staged, slab, device, bank_gpu, limit = map(int, capacity.one(frame, BANK, 'expert bank'))
        require((requested, slots, staged, slab, device, bank_gpu)
                == (384, 512, 0, 512 * 2662400, 512 * 2662400, gpu)
                and max(mixed, device, gpu * trace.ROW_BYTES) <= limit, 'standalone expert bank changed')
        pieces, copies = capacity.expected_store(rows, gpu, maximum)
        require(tuple(map(int, capacity.one(frame, STORE, 'attention store'))) == (0, pieces, 0, copies),
                'expected checked copy writer')
        geometries.append(placement)
        windows.append(dict(mode=mode, maximum_rows=maximum, mixed_fp16_bytes=mixed,
                            copy_pieces=pieces, copy_D2D_bytes=copies))
        kv_stages.append(sweep.physical.verify_kv(frame, rows, start=placement['start']))
    old_geometries = [{k: v for k, v in p.items() if k != 'kv_stage'} for p in old['passes']]
    old_kv = [p['kv_stage'] for p in old['passes']] if split else [control['kv_stage']]
    tap = actual['tap']
    old_tap = {**old['tap'], 'layer_digests': {int(k): v for k, v in old['tap']['layer_digests'].items()}}
    return dict(final_slot_consumed=True, windows=windows, geometry=geometries, kv=kv_stages, tap=tap,
                bridge=dict(geometry=geometries == old_geometries and
                            actual['original_host_rows'] == old['original_host_rows'],
                            kv=kv_stages == old_kv, tap=tap == old_tap))


def save(row):
    bank.stage.write(ROOT / 'record.json', row)
    table = bank.previous.read(bank.RESULT)
    table[KEY] = row
    bank.stage.write(bank.RESULT, table)


def prepare():
    require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'inspect any earlier attempt first')
    revision = validation.git('rev-parse', 'HEAD').decode().strip()
    plan, *_ = inputs(revision)
    ROOT.mkdir(mode=0o700)
    for name in ARMS:
        for folder in ('cache', 'tmp'):
            (ROOT / name / folder).mkdir(mode=0o700, parents=True)
    save(dict(plan=plan, stage='prepared', active=False, ownership_closed=True, outcomes={},
              complete=False, passed=False, speed_eligible=False))


def run(name):
    row = bank.previous.read(ROOT / 'record.json')
    earlier = tuple(ARMS)[:list(ARMS).index(name)]
    require(row == validation.committed(bank.RESULT, (KEY,)) and row['stage'] in ('prepared', 'running')
            and not row['active'] and row['ownership_closed'] and tuple(row['outcomes']) == earlier
            and all(r['passed'] for r in row['outcomes'].values()), 'commit the frozen plan and preceding outcomes')
    plan, base, envs, controls = inputs(row['plan']['source_commit'])
    require(row['plan'] == plan, 'qualification inputs changed')
    vectors = {}
    for arm in earlier:
        vector, digest = read_logits(vector_path(arm), plan['vocabulary'])
        require(digest == row['outcomes'][arm]['logits_sha256'], 'prior vector changed')
        vectors[arm] = vector
    root = ROOT / name
    require(not (root / 'execution.json').exists() and not vector_path(name).exists(), 'inspect existing arm owner')
    cursor, = (line.removeprefix('-- cursor: ') for line in subprocess.check_output(
        ['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'], text=True, timeout=15).splitlines()
        if line.startswith('-- cursor: '))
    outcome = dict(complete=False, host_probe_accepted=False)
    owner = owner_module.Owner(root / 'owned', lambda: bank.stage.write(
        root / 'execution.json', dict(active=bool(owner.active), commands=owner.commands, outcome=outcome)))
    case = plan['arms'][name]
    final = name == list(ARMS)[-1]
    try:
        entry, stdout, stderr = owner.run(name, case['command'], envs[name], bank.P, wall=case['wall'], **plan['budgets'])
        outcome['native_exit_code'] = entry['exit_code']
        require(owner_module.closed(entry) and entry['exit_code'] == 0, 'native exit or ownership failed')
        outcome.update(evidence(stdout.read_text(), stderr.read_text(), entry['pid'], base, case, controls[name]))
        vectors[name], outcome['logits_sha256'] = read_logits(vector_path(name), plan['vocabulary'])
        require(inputs(plan['source_commit'])[0] == plan, 'frozen inputs changed during execution')
        if final:
            basis.comparison.shared.models.model_pins(base['configuration'], base['model_assets'], full=True)
            a, b, c = ARMS
            outcome['contrasts'] = {f'{x}/{y}': compare_logits(vectors[x], vectors[y])
                                    for x, y in ((a, b), (b, c), (a, c))}
        outcome.update(complete=True, host_probe_accepted=True)
    except BaseException as error:
        outcome['error'] = repr(error)
    finally:
        validation.finish(outcome, owner, cursor, base['boot'])
        passed = outcome['passed'] = outcome['passed'] and outcome.get('driver_after') == base['driver']
        row['outcomes'][name] = outcome
        done = passed and final
        row.update(stage='closed' if done else 'running' if passed else 'failed', complete=done,
                   passed=done, active=bool(owner.active), ownership_closed=outcome['ownership_closed'])
        owner.persist()
        save(row)
    require(passed, outcome.get('error') or 'inspect the logit diagnostic outcome')
    print(name, 'observed final-slot logits', outcome['logits_sha256'], flush=True)


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(action in ('prepare', *ARMS) and sys.executable == basis.reference.model.PYTHON,
            'use the pinned interpreter and a planned logit stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        prepare() if action == 'prepare' else run(action)
