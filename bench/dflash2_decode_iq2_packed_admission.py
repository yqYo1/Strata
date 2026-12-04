"""Admit exact IQ2_S decode dispatch on the same DFlash2 executable."""

import fcntl
from hashlib import sha256
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_decode_cpu_top5_admission as stock
import dflash2_decode_iq2_packed_build as build
import dflash2_decode_qsa_grid_admission as suite
import generation_engine


bank, basis, retained, require = stock.bank, stock.basis, stock.retained, stock.require
validation = basis.validation
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_iq2_packed_admission_v1'
ROOT = bank.B / KEY.replace('_', '-')
HOST_KEY = 'dflash2_decode_iq2_packed_host_v2'
HOST_ROOT = bank.B / HOST_KEY.replace('_', '-')
BUILT = '02c841922eed843934164ff292ee7aad934d756e'
FIRST_HOST = 'efae515142482d24c5e4c75444ece1dd34506a9f'
HOST_LIMITS = dict(wall=30, cpu=30, rss_cap=1 << 30, text_cap=256 << 10,
                   file_cap=1 << 20, total_cap=2 << 20)
MODES = build.MODES
FLAG = build.COMPARISON['selector']
AUDIT = 'STRATA_IQ2_PAIR_AUDIT'


def checked_build():
    row = bank.previous.read(build.ROOT / 'record.json')
    build.check(row)
    saved = build.builder.compact(row)
    require(saved == bank.previous.historic(FIRST_HOST, build.KEY), 'retain the original failed host attempt')
    recovered = dict(saved, ownership_closed=True)
    refusal = recovered.pop('iq2_phase_host')
    entry = row['commands'][-1]
    require(recovered == bank.previous.historic(BUILT, build.KEY)
            and recovered['stage'] == 'built' and recovered['passed'] and recovered['complete']
            and refusal['binary'] == row['binaries'][build.HOST_TARGET] and not refusal['passed'] and not refusal['cases']
            and len(row['commands']) == 3 and not row['active']
            and all(build.builder.ownership.closed(item) for item in row['commands'][:-1])
            and entry['argv'] == [refusal['binary']['path'], '--pair=0']
            and entry['error'] == "RuntimeError('artifact cap')" and not entry['observation_complete']
            and entry['direct_child_reaped'] and entry['session_empty'] and not entry['survivors'],
            'require the unchanged build and the reaped output-budget refusal')
    return row, bank.signature(recovered)


def host_plan(revision, build_row, identity):
    owner_source = Path(build.builder.ownership.__file__).resolve().relative_to(bank.P).as_posix()
    sources = {}
    for name in (THIS, build.THIS, owner_source):
        path = bank.P / name
        require(path.read_bytes() == validation.git('show', f'{revision}:{name}'), 'commit the host input: ' + name)
        sources[name] = bank.sha(path)
    binary = build_row['binaries'][build.HOST_TARGET]
    env = dict(build_row['recipe']['environment'], TMPDIR=str(HOST_ROOT / 'tmp'),
               XDG_CACHE_HOME=str(HOST_ROOT / 'cache'), STRATA_IQ2_PAIR_AUDIT='1',
               STRATA_IQ_SINGLE_EXACT='0', STRATA_IQ_MT_MIN='2')
    cases = {}
    for mode in MODES:
        expected = ('iq2_phase_scope packed_index=PASS\n' if mode == 'packed-index' else '') + \
            build.HOST_SUCCESS.format(enabled=int(mode != '0'))
        cases[mode] = dict(command=[binary['path'], '--pair=' + mode],
                          environment_sha256=bank.signature(dict(env, STRATA_IQ2_PAIR=mode)),
                          stdout_sha256=sha256(expected.encode()).hexdigest())
    return dict(source_commit=revision, sources=sources, native_build_sha256=identity, original_attempt=FIRST_HOST,
                binary=binary, cases=cases, limits=HOST_LIMITS), env


def host_stage(action):
    native, identity = checked_build()
    if action == 'prepare-host':
        require(not HOST_ROOT.exists() and HOST_KEY not in validation.committed(bank.RESULT), 'fresh host probe required')
        plan, _ = host_plan(validation.git('rev-parse', 'HEAD').decode().strip(), native, identity)
        for name in ('tmp', 'cache'):
            (HOST_ROOT / name).mkdir(parents=True, mode=0o700)
        stock.save(dict(plan=plan, stage='prepared', passed=False, outcomes={}, ownership_closed=True),
                   root=HOST_ROOT, key=HOST_KEY)
        return

    row = bank.previous.read(HOST_ROOT / 'record.json')
    plan, env = host_plan(row['plan']['source_commit'], native, identity)
    require(row == validation.committed(bank.RESULT, (HOST_KEY,)) and row['stage'] == 'prepared'
            and plan == row['plan'] and not (HOST_ROOT / 'execution.json').exists(), 'check the committed host plan')
    owners = build.builder.ownership
    owner = owners.Owner(HOST_ROOT / 'owned', lambda: bank.stage.write(HOST_ROOT / 'execution.json', owner.commands))
    try:
        for mode, case in plan['cases'].items():
            entry, out, err = owner.run(mode, case['command'], dict(env, STRATA_IQ2_PAIR=mode),
                                        build.TREE, **plan['limits'])
            receipt = dict(exit_code=entry['exit_code'], error=entry.get('error'), ownership_closed=owners.closed(entry),
                           stdout_sha256=bank.sha(out), stderr_bytes=err.stat().st_size)
            row['outcomes'][mode] = receipt
            require(receipt['ownership_closed'] and receipt['exit_code'] == 0 and receipt['stderr_bytes'] == 0
                    and receipt['stdout_sha256'] == case['stdout_sha256']
                    and bank.sha(plan['binary']['path']) == plan['binary']['sha256'], 'host phase failed: ' + mode)
        row.update(stage='closed', passed=True)
    except BaseException as error:
        row.update(stage='failed', error=repr(error))
        raise
    finally:
        row['ownership_closed'] = owner.active is None and all(owners.closed(entry) for entry in owner.commands)
        stock.save(row, root=HOST_ROOT, key=HOST_KEY)
    print('All three CPU phase modes passed on the retained executable.', flush=True)


def native_build():
    native, identity = checked_build()
    phase = validation.committed(bank.RESULT, (HOST_KEY,))
    plan, _ = host_plan(phase['plan']['source_commit'], native, identity)
    require(phase == bank.previous.read(HOST_ROOT / 'record.json') and phase['plan'] == plan
            and phase['stage'] == 'closed' and phase['passed'] and phase['ownership_closed']
            and tuple(phase['outcomes']) == MODES and native['decode_comparison'] == build.COMPARISON
            and all(r['ownership_closed'] and r['exit_code'] == 0 and r['stderr_bytes'] == 0
                    and r['stdout_sha256'] == plan['cases'][mode]['stdout_sha256']
                    for mode, r in phase['outcomes'].items()), 'require every exact same-build CPU phase check')
    return native, identity, bank.signature(phase)


def inputs(revision):
    native, identity, host_identity = native_build()
    ctx = retained.jit_experiment()
    base = ctx.baseline()
    binary = native['binaries']['strata']
    require(native['driver'] == base['driver'], 'the model reference driver changed')
    args = base['validated_dflash2_args']
    for name, value in (('--pcie-frac', '0'), ('--adapt-swaps', '0'), ('--spec', '4'),
                        ('--draft', 'dflash2'), ('--max-context', '262144')):
        require(args.count(name) == 1 and args[args.index(name) + 1] == value, 'unexpected model argument: ' + name)
    require('--no-spec-split' in args, 'require the stock verifier split policy')

    probe = suite.request_ids(Path(base['configuration']['tokenizer']))
    reference = validation.committed(bank.RESULT, ('dflash2_decode_kv_admission_v1',))
    request = probe['ids'], probe['generated']
    require(probe['thinking'] and len(request[0]) == reference['read_tokens'] == stock.EXPECTED_PROMPT
            and request[1] == reference['output_cap'] == stock.OUTPUT
            and sha256(suite.wire(*request)).hexdigest() == probe['wire_sha256'] == reference['wire_sha256'],
            'require the original counted short thinking request')

    pins = retained.previous.context.pin_reader(ctx.pins, (
        THIS, build.THIS, suite.THIS, stock.THIS, 'tools/sycl/generation_engine.py',
        'tools/sycl/check_dflash2_model.py', 'tools/sycl/engine_once.py', 'tools/sycl/ur_validation.py'))(revision)
    cases, environments = {}, {}
    for index, mode in enumerate(MODES):
        root = ROOT / mode
        env = suite.native_environment(base, ctx.environment(base, dict(root=str(root), index=index, arm=mode)))
        require(env.get(FLAG) == build.REFERENCE_MODE and not any(k in env for k in (stock.FLAG, 'STRATA_TRACE'))
                and env.get(AUDIT, '0') == env.get('STRATA_CPU_WORK_CENSUS', '0') == '0',
                'require the measured IQ2_S paired reference without observers')
        env.update({FLAG: mode, AUDIT: '1', 'STRATA_TRACE': '1', 'LD_DEBUG': 'libs',
                    'UR_ENABLE_LAYERS': 'UR_LAYER_PARAMETER_VALIDATION',
                    'UR_LOG_VALIDATION': f'level:warning;flush:warning;output:file,{root / "validation.log"}'})
        env.pop('UR_LOG_TRACING', None)
        environments[mode] = env
        cases[mode] = dict(arm=mode, root=str(root), command=[binary['path'], '--serve', *args], binary=binary,
                           environment_sha256=bank.signature(env), limits=stock.LIMITS)
    normalized = [{k: v.replace(cases[mode]['root'], '<case>') for k, v in env.items() if k != FLAG}
                  for mode, env in environments.items()]
    require(all(env == normalized[0] for env in normalized), 'another native setting changed')
    fields = dict(source_commit=revision, source_inputs=dict(files=len(pins), sha256=bank.signature(pins)),
        cases=cases, binary=binary, native_source_commit=native['native_source_commit'], build_sha256=identity,
        phase_host_sha256=host_identity,
        wire_sha256=probe['wire_sha256'], read_tokens=len(request[0]), output_cap=request[1],
        reference_build=base['native_build_sha256'], profile=base['expert_ranking'],
        profile_sha256=base['expert_ranking_sha256'], boot=base['boot'], driver=base['driver'],
        runtime_manifest=base['runtime_manifest'], draft_assets=base['dflash2_assets'],
        model_assets_sha256=bank.signature(base['model_assets']))
    return fields, environments, request, base


def route(text, result, prompt, mode):
    (header,) = list(re.finditer(stock.footer.HEADER, text, re.M))
    (copy,) = list(re.finditer(stock.footer.COPY, text, re.M))
    require(header.end() < copy.start() and tuple(map(int, header.groups())) ==
            (prompt, 0, prompt, result['generated'], result['accepted'], result['offered']),
            'the short native work differs from its wire receipt')
    counts = dict(zip(stock.footer.COPY_KEYS, map(int, copy.groups()), strict=True))
    require(all(counts[k] == 0 for k in stock.footer.COPY_KEYS[:6]), 'unexpected PCIe expert staging')
    sample = dict(prompt_tokens=prompt, reused_tokens=0, read_tokens=prompt, generated_tokens=result['generated'])
    (audit,) = generation_engine.iq2_pair_evidence(text, [sample], int(mode != '0'))
    require(audit['nt1_rows'] > 0, 'require actual IQ2_S single-token work on this request')
    return dict(expert_work=counts, audit=audit)


def run(row, environments, request, base, mode):
    plan = row['plan']

    def inspect(_stdout, text, outcome):
        retained.jit_profile(text, plan['profile'])
        outcome['route'] = route(text, outcome['request'], plan['read_tokens'], mode)
        if mode != MODES[0]:
            reference = row['outcomes'][MODES[0]]
            original, candidate = reference['route'], outcome['route']
            require(outcome['request'] == reference['request'] and original['expert_work'] == candidate['expert_work']
                    and all(original['audit'][key] == candidate['audit'][key] for key in ('row_ops', 'nt1_rows')),
                    'the paired producer changed output, draft or executed expert work')
        require(all(bank.sha(path) == digest for path, digest in plan['draft_assets'].items()),
                'the DFlash2 drafter assets changed')
        basis.comparison.shared.models.model_pins(base['configuration'], base['model_assets'], full=False)

    outcome = suite.run_case(plan['cases'][mode], environments[mode], request, base, inspect, validate_device=True)
    row['outcomes'][mode] = outcome
    complete = outcome['passed'] and mode == MODES[-1]
    row.update(stage='closed' if complete else 'running' if outcome['passed'] else 'failed',
               complete=complete, passed=complete, ownership_closed=outcome['ownership_closed'])
    stock.save(row, root=ROOT, key=KEY)
    require(outcome['passed'], outcome.get('error') or 'the short IQ2_S case failed')


def main(action):
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare-host', 'host', 'prepare', *MODES),
            'use the pinned Python and the next IQ2_S admission stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        if action in ('prepare-host', 'host'):
            host_stage(action)
        elif action == 'prepare':
            require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'one IQ2_S admission cohort')
            plan, _, _, _ = inputs(validation.git('rev-parse', 'HEAD').decode().strip())
            for case in plan['cases'].values():
                for name in ('tmp', 'cache'):
                    (Path(case['root']) / name).mkdir(parents=True, mode=0o700)
            stock.save(dict(plan=plan, stage='prepared', outcomes={}, complete=False, passed=False,
                            ownership_closed=True, active=False), root=ROOT, key=KEY)
        else:
            row = bank.previous.read(ROOT / 'record.json')
            require(row == validation.committed(bank.RESULT, (KEY,)) and row['stage'] in ('prepared', 'running')
                    and not row['active'] and row['ownership_closed']
                    and tuple(row['outcomes']) == MODES[:MODES.index(action)], 'commit the exact next admission case')
            plan, environments, request, base = inputs(row['plan']['source_commit'])
            require(plan == row['plan'], 'a frozen IQ2_S admission input changed')
            run(row, environments, request, base, action)


if __name__ == '__main__':
    main(*sys.argv[1:])
