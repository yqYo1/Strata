"""Check the production Q6_K C3 call on the pinned short thinking request."""
from hashlib import sha256
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_decode_drafter_trim_admission as scaffold
import dflash2_decode_q6_c3_build as build
import dflash2_prefill_dual_aot_continuation as reference


bank, basis, require = scaffold.bank, scaffold.basis, scaffold.require
suite, primary, validation = scaffold.suite, scaffold.primary, scaffold.validation
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_q6_c3_admission_v2'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('reference', 'c3')
FLAG = 'STRATA_SYCL_DFLASH2_DRAFT_HEAD_C3'
FOOTER = re.compile(r'^strata serve: DFLASH2_DRAFT_HEAD q6_c3_calls=(\d+)$', re.M)
INPUT, OUTPUT = 82, 32
PLAN = dict(order=list(ORDER), input=INPUT, output=OUTPUT, context=262144,
            scope='Use two checked native processes on the same coherent executable. Change only the eager '
                  'three-column draft-head selector. Require the 106299-row head, real C3 dispatch and quiet '
                  'validation. Match the short thinking request and draft work before sustained timing.')


def native():
    row = bank.previous.read(build.ROOT / 'record.json')
    compact = build.builder.compact(row)
    require(build.legacy.retained.closed(row, 'built')
            and compact == validation.committed(bank.RESULT, (build.KEY,)),
            'commit the complete C3 build before native admission')
    recovered = build.source.blobs(bank.P, row['native_source_commit'], row['source_files'])
    require(all(sha256(raw).hexdigest() == row['source_files'][name] == bank.sha(build.TREE / name)
                for name, raw in recovered), 'recover the exact measured native materialization')
    actual = row['actual_inputs']
    require(actual['uncovered'] == 0 and not actual['partial_archive_reuse']
            and all(bank.sha(path) == digest for group in bank.previous.ACTUAL
                    for path, digest in actual[group].items())
            and all(bank.sha(path) == digest for path, digest in row['configured_files'].items())
            and all(bank.sha(value['path']) == value['sha256'] for value in row['binaries'].values()),
            'the original configured, compiled, linked or executable inputs changed')
    return row, bank.signature(compact)


def inputs(revision):
    base = reference.closed_jit_baseline()
    row, identity = native()
    require(row['base_binary'] == base['binary'] and row['base_build_sha256'] == base['native_build_sha256'],
            'the candidate and retained dual-image foundation differ')
    ctx = reference.jit_experiment()
    pins = ctx.pins(revision)
    for name in (THIS, scaffold.THIS, suite.THIS, 'bench/dflash2_decode_q6_c3_build.py',
                 'tools/sycl/check_dflash2_model.py', 'tools/sycl/engine_once.py',
                 'tools/sycl/native_request_protocol.py', 'tools/sycl/ur_validation.py'):
        path = bank.P / name
        require(path.read_bytes() == validation.git('show', f'{revision}:{name}'),
                'commit the exact short admission input ' + name)
        pins[name] = bank.sha(path)
    cfg = primary.speed.generation.configuration(base, dict(root=str(ROOT), index=0))
    ranking_index = cfg['args'].index('--expert-profile') + 1
    require(cfg['args'][ranking_index] == base['expert_ranking'],
            'the effective ranking must match the measured configuration')
    prompt = suite.request_ids(Path(cfg['tokenizer']))
    request = (prompt['ids'], OUTPUT)
    require(prompt['thinking'] and len(request[0]) == INPUT and prompt['generated'] == OUTPUT
            and sha256(suite.wire(*request)).hexdigest() == prompt['wire_sha256'],
            'the pinned short thinking request changed')
    envs, cases = {}, []
    binary = row['binaries']['strata']
    for index, arm in enumerate(ORDER):
        root = ROOT / arm
        env = suite.native_environment(base, ctx.environment(base, dict(root=str(root), index=index, arm=arm)))
        require(FLAG not in env and 'UR_LOG_TRACING' not in env, 'unexpected inherited selector or trace')
        env.update({FLAG: str(index), 'LD_DEBUG': 'libs', 'STRATA_TRACE': '1',
                    'UR_ENABLE_LAYERS': 'UR_LAYER_PARAMETER_VALIDATION',
                    'UR_LOG_VALIDATION': f'level:warning;flush:warning;output:file,{root / "validation.log"}'})
        envs[arm] = env
        cases.append(dict(arm=arm, root=str(root), binary=binary, command=[binary['path'], '--serve', *cfg['args']],
                          environment_sha256=bank.signature(env), limits=primary.speed.generation.model.LIMITS))
    normalized = [{k: v.replace(case['root'], '<case>') for k, v in envs[case['arm']].items() if k != FLAG}
                  for case in cases]
    require(normalized[0] == normalized[1], 'another pre-exec setting changed between the arms')
    return dict(source_commit=revision, source_inputs=dict(files=len(pins), sha256=bank.signature(pins)),
                native_source_commit=row['native_source_commit'], build_sha256=identity,
                boot=base['boot'], driver=base['driver'], runtime_manifest=base['runtime_manifest'],
                expert_ranking=base['expert_ranking'], expert_ranking_sha256=base['expert_ranking_sha256'],
                cases=cases, plan=PLAN, wire_sha256=prompt['wire_sha256']), envs, base, request


def run(row, envs, base, request, arm):
    case = row['cases'][ORDER.index(arm)]

    def inspect(_, text, outcome):
        primary.continuation.standard.profiles.check_profile_startup(
            text, 'original', path=Path(row['expert_ranking']))
        basis.comparison.shared.models.model_pins(base['configuration'], base['model_assets'], full=False)
        require(all(bank.sha(p) == h for p, h in base['dflash2_assets'].items()), 'DFlash2 assets changed')
        calls, = map(int, FOOTER.findall(text))
        require(text.count('strata dflash2: 106299-token draft head ') == 1
                and (calls > 0 if arm == 'c3' else calls == 0),
                'the measured three-column projection route was not selected as planned')
        outcome['q6_c3_calls'] = calls
        if arm == 'c3':
            require(outcome['request'] == row['outcomes']['reference']['request'],
                    'short generated IDs or draft work changed')

    outcome = suite.run_case(case, envs[arm], request, base, inspect, validate_device=True)
    row['outcomes'][arm] = outcome
    complete = outcome['passed'] and arm == ORDER[-1]
    row.update(stage='closed' if complete else 'running' if outcome['passed'] else 'failed',
               passed=complete, complete=complete, ownership_closed=outcome['ownership_closed'])
    scaffold.save(row)
    require(outcome['passed'], outcome.get('error', 'C3 native admission failed'))


if __name__ == '__main__':
    scaffold.KEY, scaffold.ROOT, scaffold.ORDER = KEY, ROOT, ORDER
    scaffold.inputs, scaffold.run = inputs, run
    scaffold.main(*sys.argv[1:])
