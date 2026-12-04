"""Qualify a completed DFlash2 route snapshot with a bounded thinking request."""

import fcntl
from hashlib import sha256
import math
from pathlib import Path
import struct
import sys

sys.dont_write_bytecode = True
import decode_segment_envelopes as envelope
import dflash2_decode_qsa_grid_admission as suite
import dflash2_decode_route_snapshot_build as build
from native_request_protocol import RequestProtocol


bank, basis, primary, require = suite.bank, suite.basis, suite.primary, suite.require
validation = basis.validation
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_route_snapshot_check_v2'
ROOT = bank.B / KEY.replace('_', '-')
FIRST_RESULT = '80e68f392'
FIRST_KEY = 'dflash2_decode_route_snapshot_check_v1'
ORDER = ('control', 'snapshot')
SELECTOR = 'STRATA_SYCL_DECODE_SEGMENT_CLOCK_REQUEST'
FLAG = 'STRATA_SYCL_DECODE_ROUTE_SNAPSHOT'
OUTPUT = 128
WIDTH, EMBEDDING, TOP_K, EXPERTS = 4, 2560, 10, 512
FORMAT = struct.Struct('<8s8Q8i10240f40i40f')
PAYLOAD = 'route-snapshot.bin'
PLAN = dict(order=list(ORDER), output_cap=OUTPUT, selector='wall:1', context=262144,
            rationale='The retained adapter accepts wall:<request> and fixes the width at four. The first 64-output '
                      'control launched nine width-four windows and rejected the newer selector syntax. Use 128 '
                      'outputs to reach all four sampled windows without changing draft settings.',
            scope='Hold the executable, 82-input thinking prompt and ordinary graph fixed. Enable the route '
                  'snapshot in one independent short process with the qualified parameter-validation settings.',
            checks='Require the same completed width-four positions and output/draft work. Bind the exact '
                   'layer-2 payload to completed window 9 and the emitted anchor and first output at its position. '
                   'Require valid extents, finite nonzero activations and nonduplicated ordered expert IDs.',
            limits='A short observed correctness check. Scope excludes sustained timing, placement speed and '
                   'adoption. Stop on the first admission or outcome failure.')


def read_payload(path, request, position):
    require(path.is_file() and path.stat().st_size == FORMAT.size, 'route snapshot is missing or has the wrong extent')
    raw = path.read_bytes()
    tag, rid, pos, window, layer, width, embd, top, experts, *fields = FORMAT.unpack(raw)
    require(tag == b'STRATAR1' and (rid, pos, window, layer, width, embd, top, experts) == (
        request, position, 9, 2, WIDTH, EMBEDDING, TOP_K, EXPERTS), 'wrong request, window, layer or payload geometry')
    inputs, outputs = fields[:WIDTH], fields[WIDTH:2 * WIDTH]
    require(all(0 <= t < 248320 for t in (*inputs, *outputs)), 'invalid verifier token IDs')
    start = 2 * WIDTH
    end = start + WIDTH * EMBEDDING
    activations = fields[start:end]
    ids, weights = fields[end:end + WIDTH * TOP_K], fields[end + WIDTH * TOP_K:]
    require(all(math.isfinite(x) for x in (*activations, *weights)) and any(activations) and any(weights)
            and all(0 <= expert < EXPERTS for expert in ids)
            and all(len(set(ids[row:row + TOP_K])) == TOP_K for row in range(0, len(ids), TOP_K)),
            'invalid activation or routing payload')
    receipt = dict(path=str(path), bytes=len(raw), sha256=sha256(raw).hexdigest(), request=rid, position=pos,
                   window=window, layer=layer, width=width, route_entries=len(ids), distinct_experts=len(set(ids)))
    return receipt, (inputs[0], outputs[0]), ids


def snapshot(path, request, position, continuation):
    receipt, token_pair, _ = read_payload(path, request, position)
    require(0 <= position < len(continuation) - 1
            and token_pair == tuple(continuation[position:position + 2]),
            'snapshot tokens do not identify the completed replay')
    return receipt


def inputs(revision):
    original = bank.previous.historic(FIRST_RESULT, FIRST_KEY)
    require(original == validation.committed(bank.RESULT, (FIRST_KEY,)) and original['stage'] == 'failed'
            and original['ownership_closed'] and original['outcomes']['control']['native_exit_code'] == 0,
            'preserve the original selector failure and operating result')
    ctx = build.context()
    native = bank.previous.read(build.ROOT / 'record.json')
    ctx.check(native, historical=True)
    base = primary.retained.baseline()
    require(native['base_binary'] == base['binary'] and native['base_build_sha256'] == base['native_build_sha256'],
            'snapshot and retained model references differ')
    pins = primary.experiment().pins(revision)
    for name in (THIS, build.THIS, suite.THIS, 'bench/sycl/decode_segment_envelopes.py',
                 'bench/sycl/decode_segment_clocks.py', 'tools/sycl/check_dflash2_model.py',
                 'tools/sycl/native_request_protocol.py', 'tools/sycl/engine_once.py', 'tools/sycl/ur_validation.py'):
        path = bank.P / name
        require(path.read_bytes() == validation.git('show', f'{revision}:{name}'), 'commit the snapshot input: ' + name)
        pins[name] = bank.sha(path)
    device = primary.speed.generation.model
    cfg = primary.speed.generation.configuration(base, dict(root=str(ROOT), index=0))
    prompt = suite.request_ids(Path(cfg['tokenizer']))
    ids = prompt['ids']
    require(len(ids) == 82 and prompt['thinking'], 'the original short thinking prompt changed')
    bins, envs = [], {}
    binary = native['binaries']['strata']
    for index, arm in enumerate(ORDER):
        root = ROOT / arm
        env = primary.curve.environment(base, dict(root=str(root), index=index))
        env = suite.native_environment(base, env)
        require(not any(key in env for key in (FLAG, SELECTOR, 'UR_LOG_TRACING'))
                and env.get('STRATA_SYCL_VERIFY_NATIVE_CAPTURE') == '0', 'require the ordinary graph without another observer')
        env.update(LD_DEBUG='libs', STRATA_TRACE='1', UR_ENABLE_LAYERS='UR_LAYER_PARAMETER_VALIDATION',
                   UR_LOG_VALIDATION=f'level:warning;flush:warning;output:file,{root / "validation.log"}')
        env[SELECTOR] = PLAN['selector']
        if arm == 'snapshot':
            env[FLAG] = str(root / PAYLOAD)
        envs[arm] = env
        bins.append(dict(arm=arm, root=str(root), command=[binary['path'], '--serve', *cfg['args']], binary=binary,
                         environment_sha256=bank.signature(env), limits=device.LIMITS))
    row = dict(source_commit=revision, source_inputs=dict(files=len(pins), sha256=bank.signature(pins)),
               native_source_commit=native['native_source_commit'], build_sha256=bank.signature(ctx.builder.compact(native)),
               boot=base['boot'], driver=base['driver'], runtime_manifest=base['runtime_manifest'],
               ids=ids, wire_sha256=sha256(suite.wire(ids, OUTPUT)).hexdigest(), plan=PLAN, cases=bins)
    return row, envs, base


def save(row):
    bank.stage.write(ROOT / 'record.json', row)
    evidence = bank.previous.read(bank.RESULT)
    evidence[KEY] = row
    bank.stage.write(bank.RESULT, evidence)


def run(row, env, base, arm):
    case = next(case for case in row['cases'] if case['arm'] == arm)
    path = Path(case['root']) / PAYLOAD
    require(not path.exists(), 'the snapshot destination must be fresh')

    def inspect(stdout, text, outcome):
        primary.continuation.standard.profiles.check_profile_startup(text, 'original')
        require('strata decode segment clocks: invalid' not in text, 'the historical clock selector was refused')
        require(all(bank.sha(path) == digest for path, digest in base['dflash2_assets'].items()),
                'DFlash2 assets changed during the snapshot check')
        basis.comparison.shared.models.model_pins(base['configuration'], base['model_assets'], full=False)
        parser = RequestProtocol(len(row['ids']), OUTPUT)
        for line in stdout.splitlines():
            if line.startswith(('RESUME ', 'PP ', 'REUSED ', 'T ', 'DONE ')):
                parser.feed(line)
        require(parser.done and bank.signature(parser.tokens) == outcome['request']['output_sha256'],
                'snapshot is not bound to the completed native output')
        outcome['positions'] = list(envelope.checked_window_walls(text.splitlines(), 1, False, WIDTH))
        if arm == 'control':
            require(not path.exists(), 'disabled snapshot wrote a payload')
            return
        control = row['outcomes']['control']
        require(control['request'] == outcome['request'] and control['positions'] == outcome['positions'],
                'observing the snapshot changed decode work or output')
        outcome['snapshot'] = snapshot(path, 1, outcome['positions'][0], row['ids'] + parser.tokens)

    outcome = suite.run_case(case, env[arm], (row['ids'], OUTPUT), base, inspect, validate_device=True)
    row['outcomes'][arm] = outcome
    complete = outcome['passed'] and arm == ORDER[-1]
    row.update(stage='closed' if complete else 'running' if outcome['passed'] else 'failed',
               complete=complete, passed=complete, ownership_closed=outcome['ownership_closed'])
    save(row)
    require(outcome['passed'], outcome.get('error', 'route snapshot check failed'))


if __name__ == '__main__':
    require(sys.executable == basis.reference.model.PYTHON and len(sys.argv) == 2
            and sys.argv[1] in ('prepare', *ORDER), 'use the pinned Python and one route snapshot check stage')
    action = sys.argv[1]
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        if action == 'prepare':
            require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'one fresh snapshot check')
            revision = validation.git('rev-parse', 'HEAD').decode().strip()
            row, _, _ = inputs(revision)
            for case in row['cases']:
                for name in ('tmp', 'cache'):
                    (Path(case['root']) / name).mkdir(mode=0o700, parents=True)
            save(dict(row, stage='prepared', outcomes={}, passed=False, complete=False, active=False, ownership_closed=True))
        else:
            row = bank.previous.read(ROOT / 'record.json')
            pinned, env, base = inputs(row['source_commit'])
            require(row == validation.committed(bank.RESULT, (KEY,)) and all(row[k] == v for k, v in pinned.items())
                    and row['ownership_closed'] and not row['active'] and row['stage'] in ('prepared', 'running')
                    and tuple(row['outcomes']) == ORDER[:ORDER.index(action)], 'commit the exact next snapshot check')
            run(row, env, base, action)
