"""Compare the draft IDs and probabilities with and without final-layer row trimming."""

import fcntl
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_decode_qsa_query_pack_admission as shared


bank, basis, primary, require = shared.bank, shared.basis, shared.primary, shared.require
build, suite, validation = shared.build, shared.suite, shared.validation
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_drafter_trim_admission_v1'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('reference', 'trimmed')
COUNTS = (7, *range(1, 8))
WIDTH = re.compile(r'^strata dflash2: final post-attention rows=(\d+) draft rows=(\d+)$', re.M)
PICK = re.compile(r'^dflash2 draft parity position=7 count=(\d+)((?: \d+/\d+)+)$', re.M)
CASES = ('tail_transitions_2046_2047_2048', 'stock_pack_context', 'stock_block_forward',
         'draft_output_span_admission', 'narrow_draft_output_guards', 'physical_drafter_tail',
         'failed_owner_containment')
PLAN = dict(order=list(ORDER), scope='The same ring fixture with the verified Q4_0 drafter pack and synthetic Q8_0 head.',
            checks='Match draft IDs and probability bits for widths one through seven. Verify the selected final row '
                   'counts, existing guards and physical drafter tail, quiet validation, closed owners and no Xe fault.',
            stop='Keep the first refusal or parity mismatch. A pass permits actual target-head admission.')


def read_fixture(stdout, stderr, arm):
    markers = tuple(re.findall(r'^dflash2 ring (\w+) PASS$', stdout, re.M))
    require(markers == CASES and 'dflash2 ring small cases=7 PASS' in stdout and 'DF2_RING_WAIT' in stdout,
            'missing or out-of-order ring fixture checks')
    rows = [tuple(map(int, match)) for match in WIDTH.findall(stderr)]
    expected = [(count + 1 if arm == 'trimmed' else 8, count) for count in (*COUNTS, 3)]
    require(rows == expected and len(rows) == stderr.count('strata dflash2: final post-attention rows=')
            and 'urEnqueueKernelLaunch' in stderr, 'wrong final row counts or missing device execution')
    picks = [(int(count), values.split()) for count, values in PICK.findall(stdout)]
    require(tuple(count for count, _ in picks) == COUNTS
            and len(picks) == stdout.count('dflash2 draft parity ')
            and all(len(values) == count for count, values in picks),
            'one complete parity record is required for each draft width')
    return dict(draft_sha256=bank.signature(picks), draft_counts=list(COUNTS), selected_rows=rows, cases=len(CASES))


def inputs(revision):
    base = build.retained.baseline()
    native, identity = shared.native_build()
    require(native['base_binary'] == base['binary'] and native['base_build_sha256'] == base['native_build_sha256'],
            'the drafter comparison and primary fallback differ')
    pack, = (p for p in base['dflash2_assets'] if p.endswith('.q4_0.pack'))
    pack_identity = dict(path=pack, sha256=base['dflash2_assets'][pack])
    require(bank.sha(pack) == pack_identity['sha256'], 'draft pack changed')
    pins = primary.experiment().pins(revision)
    for name in (THIS, shared.THIS, suite.THIS, build.THIS, 'tools/sycl/engine_once.py', 'tools/sycl/ur_validation.py'):
        require((bank.P / name).read_bytes() == validation.git('show', f'{revision}:{name}'),
                'commit the exact drafter admission input ' + name)
        pins[name] = bank.sha(bank.P / name)
    cases, environments = [], {}
    binary = native['binaries'][build.DRAFT_FIXTURE]
    for index, arm in enumerate(ORDER):
        root = ROOT / arm
        env = suite.native_environment(base, primary.curve.environment(base, dict(root=str(root), index=index)))
        require(all(name not in env for name in (build.TRIM_FLAG, shared.FLAG, 'STRATA_TRACE', 'STRATA_DF2_TIMING')),
                'unexpected inherited decoder or timing setting')
        env.update({build.TRIM_FLAG: str(index), 'STRATA_DF2_TIMING': '1'}, LD_DEBUG='libs',
                   UR_ENABLE_LAYERS='UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION',
                   UR_LOG_TRACING='level:info;flush:info;output:stderr',
                   UR_LOG_VALIDATION=f'level:warning;flush:warning;output:file,{root / "validation.log"}')
        cases.append(dict(arm=arm, root=str(root), command=[binary['path'], '--small', pack], binary=binary,
                          environment_sha256=bank.signature(env), limits=bank.device.SMALL))
        environments[arm] = env
    normalized = [{k: v.replace(case['root'], '<case>') for k, v in environments[case['arm']].items()
                   if k != build.TRIM_FLAG} for case in cases]
    require(normalized[0] == normalized[1], 'a setting besides final row trimming changes between processes')
    fields = dict(source_commit=revision, source_inputs=dict(files=len(pins), sha256=bank.signature(pins)),
                  native_source_commit=native['native_source_commit'], build_sha256=identity, pack=pack_identity,
                  boot=base['boot'], driver=base['driver'], runtime_manifest=base['runtime_manifest'], plan=PLAN, cases=cases)
    return fields, environments, base


def save(row):
    bank.stage.write(ROOT / 'record.json', row)
    entries = bank.previous.read(bank.RESULT)
    entries[KEY] = row
    bank.stage.write(bank.RESULT, entries)


def run(row, environments, base, arm):
    case = next(c for c in row['cases'] if c['arm'] == arm)

    def inspect(stdout, stderr, outcome):
        outcome['fixture'] = read_fixture(stdout, stderr, arm)
        require(bank.sha(row['pack']['path']) == row['pack']['sha256'], 'draft pack changed during the fixture')
        if arm == 'trimmed':
            require(outcome['fixture']['draft_sha256'] == row['outcomes']['reference']['fixture']['draft_sha256'],
                    'trimmed draft IDs or probability bits differ')

    outcome = suite.run_case(case, environments[arm], None, base, inspect, validate_device=True)
    row['outcomes'][arm] = outcome
    complete = outcome['passed'] and arm == ORDER[-1]
    row.update(stage='closed' if complete else 'running' if outcome['passed'] else 'failed',
               passed=complete, complete=complete, ownership_closed=outcome['ownership_closed'])
    save(row)
    require(outcome['passed'], outcome.get('error', 'drafter trim admission failed'))


def main(action):
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', *ORDER),
            'use the pinned Python and one drafter trim admission stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        if action == 'prepare':
            require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'one fresh admission cohort')
            revision = validation.git('rev-parse', 'HEAD').decode().strip()
            row, _, _ = inputs(revision)
            for case in row['cases']:
                for name in ('tmp', 'cache'):
                    (Path(case['root']) / name).mkdir(mode=0o700, parents=True)
            save(dict(row, stage='prepared', outcomes={}, complete=False, passed=False, ownership_closed=True, active=False))
        else:
            row = bank.previous.read(ROOT / 'record.json')
            pinned, environments, base = inputs(row['source_commit'])
            require(row == validation.committed(bank.RESULT, (KEY,)) and all(row[k] == v for k, v in pinned.items())
                    and row['ownership_closed'] and not row['active'] and row['stage'] in ('prepared', 'running')
                    and tuple(row['outcomes']) == ORDER[:ORDER.index(action)], 'commit the exact next admission stage')
            run(row, environments, base, action)


if __name__ == '__main__':
    main(*sys.argv[1:])
