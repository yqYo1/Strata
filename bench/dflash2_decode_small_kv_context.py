"""Qualify the smaller DFlash2 KV layout at the engine's physical context limit."""

import fcntl
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_decode_small_kv_admission as admission
import dflash2_prefill_ple_prefix_context as original

build, bank, require = admission.build, admission.bank, admission.require
physical, basis = original.physical, original.basis
timing = original.timing
THIS = str(Path(__file__).resolve().relative_to(bank.P))
KEY = 'dflash2_decode_small_kv_physical_v1'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = physical.ORDER
REFERENCE_COMMIT = '4a06ba47c'
ALLOC = re.compile(r'^strata generate: KV streaming: 12288 of 262144 cells per QSA layer in VRAM, '
                   r'the K/V in (\d+\.\d+) GiB of pinned RAM$', re.M)
MATCH = ('window', 'gpu_rows', 'host_rows', 'batched_rows', 'kv_stage', 'generated_ids',
         'output_ids_sha256', 'final_slot_consumed')
PLAN = dict(physical.PLAN, scope='Check the exact V3 direct-reader standalone fixtures with 12288 resident cells. '
                                'Use their historical control at 20480 cells and the current same-build Arc fixture.',
            gates='Verify host bounds, 16385 inputs and four output IDs, then the 262144th input with zero output. '
                  'Require actual 12288-cell admission, the original fallback modes, identical per-layer KV work '
                  'and closed owners. Live RESTORE and sustained timing follow separately.')


def qualified():
    native = bank.previous.read(build.ROOT / 'record.json')
    build.check(native)
    proof = bank.previous.read(admission.ROOT / 'record.json')
    require(proof == admission.validation.committed(bank.RESULT, (admission.KEY,))
            and proof['stage'] == 'closed' and proof['complete'] and proof['passed'] and proof['ownership_closed']
            and tuple(proof['outcomes']) == admission.ORDER
            and all(p['passed'] and p['ownership_closed'] and not p['fresh_faults']
                    for p in proof['outcomes'].values())
            and proof['native_source_commit'] == native['native_source_commit']
            and proof['native_build_sha256'] == bank.signature(build.builder.compact(native))
            and proof['binary'] == native['binaries']['strata']
            and proof['fixture_sha256'] == bank.signature(native['fixture'])
            and native['fixture']['passed'] and proof['free_vram_delta_mib'] > 0,
            'require the committed same-build resident KV fixture and both native admission cases')
    return native, proof


def reference():
    saved = bank.previous.read(original.ROOT / 'record.json')
    commit = bank.previous.historic(REFERENCE_COMMIT, original.KEY)
    require(basis.compact(saved) == commit and timing.wait.retained.closed(saved, 'closed')
            and saved['outcomes']['full-copy']['final_slot_consumed']
            and saved['outcomes']['short-copy']['generated_ids'] == 4,
            'recover the original direct-reader V3 physical checks')
    return saved, bank.signature(commit)


def with_small_request(args):
    result = list(args)
    index = result.index('--kv-resident') + 1
    require(result.count('--kv-resident') == 1 and result[index] == '20480'
            and '--no-token-graph' in result, 'retain the original KV geometry and safety settings')
    result[index] = '12288'
    return result


def experiment():
    ctx = physical.experiment()
    ctx.ROOT, ctx.KEY, ctx.ORDER = ROOT, KEY, ORDER
    old_environment, old_evidence = ctx.environment, ctx.evidence

    def direct_environment(row, case):
        return dict(old_environment(row, case), STRATA_SYCL_PREFILL_PLE_EARLY_READ='1',
                    STRATA_SYCL_PREFILL_PLE_RECORD_WINDOW='all', **{timing.SELECTOR: '0'})

    def environment(row, case):
        env = direct_environment(row, case)
        require(admission.FLAG not in env and 'STRATA_KV_MAIN_OFF' not in env
                and env.get('STRATA_SYCL_DECODE_KV_COALESCED', '0') == '0',
                'require original streamed scalar KV and immutable switch')
        return dict(env, **{admission.FLAG: '1'})

    def inputs(revision):
        native, proof = qualified()
        old, evidence = reference()
        require(old['native_source_commit'] == native['native_base_commit']
                and old['native_build_sha256'] == native['base_build_sha256']
                and all(old[k] == proof[k] for k in ('boot', 'driver', 'runtime_manifest')),
                'physical control must use the measured V3 base and runtime')
        manifest = old['runtime_manifest']
        providers = bank.previous.read(Path(manifest['path']))
        require(bank.sha(manifest['path']) == manifest['sha256'] and len(providers) == manifest['files']
                and all(bank.sha(p) == digest for p, digest in (providers | old['dflash2_assets']).items()),
                'runtime or draft assets changed')
        basis.comparison.shared.models.model_pins(old['configuration'], old['model_assets'], full=False)
        paths = {*old['sources'], *native['controller_sources'], THIS, admission.THIS, original.THIS}
        pins = build.source.pin(bank.P, sorted(paths))['source_sha256']
        require(bank.stage.hashed(dict(build.source.blobs(bank.P, revision, pins))) == pins
                and all(pins[p] == h for p, h in old['sources'].items()),
                'commit the exact context controller and the original fixture inputs')
        fields = ('configuration', 'environment_template', 'model_assets', 'native_validation_probe', 'driver',
                  'boot', 'runtime_manifest', 'dflash2_assets', 'vocab_size', 'draft_arguments')
        return dict({k: old[k] for k in fields}, source_commit=revision, sources=pins, budgets=ctx.BUDGET,
                    plan=PLAN, prior_physical_sha256=evidence, admission_sha256=bank.signature(proof),
                    native_source_commit=native['native_source_commit'], native_build_sha256=proof['native_build_sha256'],
                    binary=native['binaries']['strata_full_context_diagnostic'],
                    host_binary=native['binaries']['full_context_diagnostic_host_test']), old

    def cases(row, old):
        launch = dict(row, configuration=dict(row['configuration'], args=row['draft_arguments']))
        result = []
        for base, name in zip(old['cases'][:len(ORDER)], ORDER, strict=True):
            case = ctx.make_case(launch, name)
            target = Path(case['fixture']['path'])
            reference_args = [str(target) if arg == base['fixture']['path'] else arg for arg in base['command'][1:]]
            require(name == base['name'] and case['command'][1:] == reference_args
                    and case['fixture']['sha256'] == base['fixture']['sha256']
                    and target.read_bytes() == ctx.token_bytes(case['tokens'])
                    and bank.signature(direct_environment(row, dict(case, root=base['root']))) ==
                        base['environment_sha256'], 'original physical input or launch changed')
            case['command'] = with_small_request(case['command'])
            result.append(case)
        return result

    def evidence(stdout, stderr, row, case, pid):
        result = old_evidence(stdout, stderr, row, case, pid)
        expected = reference()[0]['outcomes'][case['name']]
        pinned, = ALLOC.findall(stderr)
        require(float(pinned) > 0 and all(result[k] == expected[k] for k in MATCH)
                and original.PREPARED not in stderr and timing.READ_MARKER not in stderr
                and timing.budget.grouped.MARKER not in stderr, 'actual resident cells or physical work changed')
        return dict(result, resident_kv_cells=12288, pinned_kv_ram_gib=float(pinned))

    def prepare():
        require(not ROOT.exists() and KEY not in basis.validation.committed(bank.RESULT), 'one immutable context plan')
        row, prior = inputs(basis.validation.git('rev-parse', 'HEAD').decode().strip())
        ROOT.mkdir(mode=0o700)
        (ROOT / 'host').mkdir(mode=0o700)
        for base in prior['cases'][:len(ORDER)]:
            name = 'full' if base['full'] else 'short'
            (ROOT / f'tokens-{name}.txt').write_bytes(ctx.token_bytes(base['tokens']))
        row['cases'] = cases(row, prior)
        for case in row['cases']:
            for name in ('tmp', 'cache'):
                (Path(case['root']) / name).mkdir(mode=0o700, parents=True)
        ctx.save(dict(row, stage='prepared', outcomes={}, complete=False, passed=False,
                      active=False, ownership_closed=True))

    def current(row):
        expected, prior = inputs(row['source_commit'])
        require(basis.compact(row) == basis.validation.committed(bank.RESULT, (KEY,))
                and all(row[k] == v for k, v in expected.items()) and row['cases'] == cases(row, prior),
                'require the preceding committed context stage and unchanged inputs')

    ctx.environment, ctx.evidence, ctx.prepare, ctx.current = environment, evidence, prepare, current
    return ctx


if __name__ == '__main__':
    (action,) = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', 'host', *ORDER),
            'select one context stage with the pinned interpreter')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        harness = experiment()
        harness.prepare() if action == 'prepare' else harness.run(action)
