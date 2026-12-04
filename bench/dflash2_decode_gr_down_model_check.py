"""Check the real decoder dispatch and exact short DFlash2 work before timing."""

import fcntl
from hashlib import sha256
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_decode_gr_down_model_build as build
import dflash2_decode_qsa_grid_admission as suite


bank, basis, primary, require = suite.bank, suite.basis, suite.primary, suite.require
validation = basis.validation
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_gr_down_model_check_v1'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('stock', 'batched')
FLAG = 'STRATA_SYCL_VERIFY_GR_DOWN4'
OUTPUT = 128
GR = re.compile(r'^strata verify decode GR: T=4 batched_down=(\d+) reads=(\d+)$', re.M)
PHASE = re.compile(r'^strata verify: phase=(prompt|decode) tokens=(\d+) ', re.M)
WINDOW = re.compile(r'^strata trace: window (\d+) (\d+)$', re.M)
PLAN = dict(order=list(ORDER), read_tokens=82, output_cap=OUTPUT, context=262144,
            scope='Same coherent DFlash2 executable and short thinking input in two fresh processes. '
                  'Check width-four capture and replay, exact output and draft work, and quiet SYCL validation.')


def capture_work(text, arm, *, trace=True):
    captures = list(suite.CAPTURE.finditer(text))
    entries = []
    for marker in GR.finditer(text):
        index = next((i for i, c in enumerate(captures) if c.start() > marker.end()), len(captures))
        require(index < len(captures), 'GR marker is not bound to a closed capture')
        capture = captures[index]
        end = captures[index + 1].start() if index + 1 < len(captures) else len(text)
        groups, tail = divmod(int(capture[2]) - 1, 48)
        phase, = PHASE.findall(text[capture.end():end])
        reads, count = int(marker[2]), int(marker[1])
        require(phase == ('decode', '4') and capture[1] == '4' and not tail and groups in (1, 2)
                and reads == 96 * groups and count == (96 if arm == 'batched' and groups == 1 else 0),
                'wrong width-four GR capture or dispatch')
        entries.append((index, reads, count))
    windows = [list(map(int, w)) for w in WINDOW.findall(text)]
    require(entries and len({e[0] for e in entries}) == len(entries) == text.count('strata verify decode GR:')
            and (not trace or any(width == 4 for _, width in windows)) and (arm == 'stock' or any(e[2] for e in entries)),
            'missing actual batched-compatible decoder capture or replay')
    return dict(captures=[list(e) for e in entries], windows=windows)


def inputs(revision):
    ctx = build.context()
    native = bank.previous.read(build.ROOT / 'record.json')
    ctx.check(native, historical=True)
    base = primary.retained.baseline()
    require(native['base_binary'] == base['binary'] and native['base_build_sha256'] == base['native_build_sha256'],
            'model candidate differs from the frozen stock reference')
    pins = primary.experiment().pins(revision)
    for name in (THIS, build.THIS, suite.THIS, 'tools/sycl/check_dflash2_model.py', 'tools/sycl/engine_once.py',
                 'tools/sycl/ur_validation.py', 'tools/sycl/native_request_protocol.py'):
        path = bank.P / name
        require(path.read_bytes() == validation.git('show', f'{revision}:{name}'), 'commit the exact model check input: ' + name)
        pins[name] = bank.sha(path)
    cfg = primary.speed.generation.configuration(base, dict(root=str(ROOT), index=0))
    prompt = suite.request_ids(Path(cfg['tokenizer']))
    ids = prompt['ids']
    require(len(ids) == PLAN['read_tokens'] and prompt['thinking'], 'the short thinking input changed')
    envs, cases = {}, []
    binary = native['binaries']['strata']
    for index, arm in enumerate(ORDER):
        root = ROOT / arm
        env = suite.native_environment(base, primary.curve.environment(base, dict(root=str(root), index=index)))
        require(FLAG not in env and 'UR_LOG_TRACING' not in env and env.get('STRATA_SYCL_VERIFY_NATIVE_CAPTURE') == '0',
                'require ordinary verifier graphs and the qualified runtime envelope')
        env.update({FLAG: str(index), 'LD_DEBUG': 'libs', 'STRATA_TRACE': '1',
                    'UR_ENABLE_LAYERS': 'UR_LAYER_PARAMETER_VALIDATION',
                    'UR_LOG_VALIDATION': f'level:warning;flush:warning;output:file,{root / "validation.log"}'})
        envs[arm] = env
        cases.append(dict(arm=arm, root=str(root), command=[binary['path'], '--serve', *cfg['args']], binary=binary,
                          environment_sha256=bank.signature(env), limits=primary.speed.generation.model.LIMITS))
    row = dict(source_commit=revision, source_inputs=dict(files=len(pins), sha256=bank.signature(pins)),
               native_source_commit=native['native_source_commit'], build_sha256=bank.signature(ctx.builder.compact(native)),
               boot=base['boot'], driver=base['driver'], runtime_manifest=base['runtime_manifest'],
               ids=ids, wire_sha256=sha256(suite.wire(ids, OUTPUT)).hexdigest(), plan=PLAN, cases=cases)
    return row, envs, base


def run(row, runtime, base, arm):
    case = next(c for c in row['cases'] if c['arm'] == arm)

    def inspect(_, text, outcome):
        primary.continuation.standard.profiles.check_profile_startup(text, 'original')
        require(all(bank.sha(p) == h for p, h in base['dflash2_assets'].items()), 'DFlash2 assets changed')
        basis.comparison.shared.models.model_pins(base['configuration'], base['model_assets'], full=False)
        outcome['gr_work'] = capture_work(text, arm)
        if arm == 'batched':
            stock = row['outcomes']['stock']
            require(outcome['request'] == stock['request'] and outcome['gr_work']['windows'] == stock['gr_work']['windows'],
                    'short output, draft work or verifier sequence changed')

    outcome = suite.run_case(case, runtime[arm], (row['ids'], OUTPUT), base, inspect, validate_device=True)
    row['outcomes'][arm] = outcome
    complete = outcome['passed'] and arm == ORDER[-1]
    row.update(stage='closed' if complete else 'running' if outcome['passed'] else 'failed',
               passed=complete, complete=complete, ownership_closed=outcome['ownership_closed'])
    save(row)
    require(outcome['passed'], outcome.get('error', 'GR model check failed'))


def save(row):
    bank.stage.write(ROOT / 'record.json', row)
    evidence = bank.previous.read(bank.RESULT)
    evidence[KEY] = row
    bank.stage.write(bank.RESULT, evidence)


if __name__ == '__main__':
    require(sys.executable == basis.reference.model.PYTHON and len(sys.argv) == 2
            and sys.argv[1] in ('prepare', *ORDER), 'use the pinned Python and one GR model check stage')
    action = sys.argv[1]
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        if action == 'prepare':
            require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'one fresh GR comparison')
            revision = validation.git('rev-parse', 'HEAD').decode().strip()
            row, _, _ = inputs(revision)
            for case in row['cases']:
                for name in ('tmp', 'cache'):
                    (Path(case['root']) / name).mkdir(mode=0o700, parents=True)
            save(dict(row, stage='prepared', outcomes={}, complete=False, passed=False, ownership_closed=True, active=False))
        else:
            row = bank.previous.read(ROOT / 'record.json')
            expected, env, base = inputs(row['source_commit'])
            require(row == validation.committed(bank.RESULT, (KEY,)) and all(row[k] == v for k, v in expected.items())
                    and row['stage'] in ('prepared', 'running') and row['ownership_closed'] and not row['active']
                    and tuple(row['outcomes']) == ORDER[:ORDER.index(action)], 'commit the exact next GR model case')
            run(row, env, base, action)
