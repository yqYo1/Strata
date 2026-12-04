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
MODES = build.MODES
FLAG = build.COMPARISON['selector']
AUDIT = 'STRATA_IQ2_PAIR_AUDIT'


def native_build():
    row = bank.previous.read(build.ROOT / 'record.json')
    require(build.legacy.retained.closed(row, 'built'), 'finish the coherent packed-index build')
    build.check(row)
    phase = row['iq2_phase_host']
    require(phase['passed'] and phase['binary'] == row['binaries'][build.HOST_TARGET]
            and tuple(phase['cases']) == MODES and row['decode_comparison'] == build.COMPARISON,
            'require every exact same-build CPU phase check')
    return row, bank.signature(build.builder.compact(row))


def inputs(revision):
    native, identity = native_build()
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
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', *MODES),
            'use the pinned Python and the next IQ2_S admission stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        if action == 'prepare':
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
