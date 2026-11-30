"""Measure host module creation on the exact cache-seeded early-PLE route."""

from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
import dflash2_prefill_module_identity as descriptors
import dflash2_prefill_ple_early_speed as timing
import dflash2_primary_driver_cache as cache
import dflash2_qsa_prefix_aot_fixture as aot_fixture
import dflash2_seeded_prefill_reference_build as reference
import module_metadata

model = descriptors.model
bank, require = model.bank, model.require
THIS = str(Path(__file__).resolve().relative_to(bank.P))
KEY = 'dflash2_seeded_prefill_module_v2'
ROOT = bank.B / KEY.replace('_', '-')
SEED_PROOF = 'ac98a9d1d3a1843fc2c0290fb9f9893df6f959bc'
FAILED_BRACKET = 'a383919ef01723a64ce44488fa3e1899c4cc8b3f'
ORDER = model.ORDER
PLAN = dict(model.PLAN,
    purpose='Measure remaining module creation on the exact closed 978 tok/s early-PLE timing route.',
    capture='Keep the full private NEO seed and safety environment in all three processes. '
            'Only the middle process collects host calls and module descriptors from exec. '
            'Record its sampled clock pairs before partitioning the trace.',
    acceptance='Match both 118785-token requests with zero reused input, the sealed donor work and the '
               'complete unchanged cache inventory per process. Use the 10% observer bracket on both '
               'positions. Separate ordered-exp QSA module intervals, including zero-call request windows. '
               'Compare their union to the clean first-prefill gap to 1000 tok/s. Retain actual times.',
    limits='Host module API intervals inside client time-to-first-output are a savings upper bound. '
           'They include cached loading and can overlap execution. No adoption or decode decision.')


def baseline():
    retained = model.baseline()
    failed = bank.previous.historic(FAILED_BRACKET, 'dflash2_seeded_prefill_module_v1')
    require(failed['stage'] == 'failed' and failed['ownership_closed'] and not failed['active']
            and len(failed['processes']) == 2 and failed['processes'][0]['passed']
            and failed['processes'][1]['error'] == "KeyError('qsa_prefix')"
            and failed['processes'][1]['native_exit_code'] == 0 and not failed['processes'][1]['fresh_faults'],
            'preserve the original trace reader failure before running the new bracket')
    collector = aot_fixture.historical_collector({'tools': retained['collector_proof']['tools']})
    probe = model.probe
    fixture = probe.pti.committed_json(probe.pti.RESULT, bank.P)[probe.METADATA_KEY]
    outcome, = fixture['outcomes']
    require(model.wait.retained.closed(fixture, 'closed') and outcome['coverage'] == {'cases': 16}
            and outcome['passed'] and not outcome['fresh_faults']
            and outcome['trace']['metadata']['matched_kernel_families'] == ['df2_q4_tile', 'df2_tap_rows']
            and fixture['tools'] == collector['tools']
            and fixture['metadata_build_sha256'] == collector['metadata_build_sha256']
            and fixture['build_sha256'] == retained['native_build_sha256']
            and all(fixture[k] == retained[k] for k in ('native_source_commit', 'runtime_manifest', 'driver', 'boot')),
            'require the closed same-runtime 16-case descriptor fixture')
    retained['collector_proof'] = dict(sha256=bank.signature(fixture), source_commit=fixture['source_commit'],
                                      build_sha256=collector['metadata_build_sha256'], tools=collector['tools'])
    proof = bank.previous.historic(SEED_PROOF, cache.EARLY_KEY)
    sealed = bank.previous.read(bank.B / cache.EARLY_KEY.replace('_', '-') / 'record.json')
    native = bank.previous.read(reference.ROOT / 'record.json')
    original = reference.archived()
    reference.context().check(native)
    require(model.wait.retained.closed(proof, 'closed') and model.basis.compact(sealed) == proof
            and proof['decision']['advance']
            and original['binaries']['strata'] == proof['binary']
            and native['archive_build_sha256'] == proof['native_build_sha256']
            and native['native_source_commit'] == proof['native_source_commit'],
            'require the exact closed early-PLE cache comparison and reproduced ELF')
    require(failed['binary'] == native['binaries']['strata'] and failed['request_hashes'] == sealed['request_hashes'],
            'the retry must preserve the V1 executable and workloads')
    shared = ('boot', 'driver', 'environment_template', 'native_validation_probe', 'configuration',
              'model_assets', 'runtime_manifest', 'template', 'ordinary_control', 'dflash2_assets',
              'validated_dflash2_args', 'selected_arm', 'selection_sha256')
    require(all(retained[key] == sealed[key] for key in shared), 'runtime or model configuration changed')
    # The 16-case collector qualification uses the same fixture bytes.
    prior_fixture = bank.previous.read(probe.retained.PRIMARY.ROOT / 'record.json')['binaries']['sycl_dflash2_test']
    require(native['binaries']['sycl_dflash2_test']['sha256'] == prior_fixture['sha256']
            and native['binaries']['sycl_dflash2_test']['bytes'] == prior_fixture['bytes'],
            'the descriptor collector safety fixture must be bit-for-bit identical')
    seed = sealed['seed']
    donor = bank.previous.historic(cache.EARLY_DONOR, timing.KEY)
    owner = donor['processes'][cache.EARLY_DONOR_INDEX]
    planned = donor['plans'][cache.EARLY_DONOR_INDEX]
    path = Path(planned['root'])
    receipt = bank.previous.read(path / 'engine-exit.json')
    require(owner['ownership_closed'] and owner['native_exit_code'] == receipt['exit_code'] == 0
            and not owner['fresh_faults'] and owner['native_identity'] == receipt['native']
            and owner['binary'] == receipt['binary'] == proof['binary']
            and receipt['boot_id'] == retained['boot'] and seed['path'] == str(path / 'cache/neo_compiler_cache')
            and seed['record_commit'] == cache.EARLY_DONOR
            and cache.driver_cache.inventory(Path(seed['path'])) == tuple(seed['inventory']) == cache.DONOR_CACHE,
            'require the original closed donor, runtime and complete seed')
    return dict(retained, binary=native['binaries']['strata'],
                native_source_commit=native['native_source_commit'],
                native_build_sha256=bank.signature(reference.builder.compact(native)),
                request_hashes=sealed['request_hashes'], frozen_prefill_work=sealed['donor_work'],
                base_physical_context_sha256=sealed['base_physical_context_sha256'],
                native_context_qualified=sealed['native_context_qualified'], seed=seed,
                seeded_receipt_sha256=bank.signature(proof),
                prior_failure_sha256=bank.signature(failed),
                archive_build_sha256=native['archive_build_sha256'])


def environment(row, plan):
    env = timing.environment(row, dict(plan, arm='early'))
    require(env['SYCL_CACHE_PERSISTENT'] == '0' and not any(k.startswith('NEO_CACHE_') for k in env),
            'preserve the original pre-exec cache and safety envelope')
    return dict(env, NEO_CACHE_DIR=str(Path(plan['root']) / 'neo'),
                NEO_CACHE_PERSISTENT='1', NEO_CACHE_STATS='0')


def route(text, plan):
    return timing.route(text, dict(plan, arm='early'))


def initialize(outcome, row, plan):
    start = time.monotonic_ns()
    cache.driver_cache.private_copy(Path(row['seed']['path']), Path(plan['root']) / 'neo',
                                    tuple(row['seed']['inventory']))
    outcome['seed_copy_ns'] = time.monotonic_ns() - start


def check_completion(outcome, row, plan):
    require(cache.driver_cache.inventory(Path(plan['root']) / 'neo') == tuple(row['seed']['inventory']),
            'the private NEO device images changed during the request pair')
    require(all(s['actual_read_tokens'] == model.READ and s['actual_reused_tokens'] == 0
                for s in outcome['samples']), 'expected two fresh long requests')


def describe(text, pid, begin, end, spans, bounds):
    modules = module_metadata.read(text, pid, begin, end)
    module_metadata.match(modules, spans['zeModuleCreate'])
    stats = module_metadata.summarize(modules)
    require(stats['kernels'] == len(spans['zeKernelCreate']), 'descriptor kernel count differs')
    qsa = [m for m in modules if any('prefix_batch_impl' in k['name'] for k in m['kernels'])]
    qsa_spans = [(m['start'], m['stop']) for m in qsa]
    return dict(total=stats, qsa_prefix=model.module_timeline.partition(
        {'qsa_prefix': qsa_spans}, begin, end, bounds))


def observation(root, pid, samples, clocks):
    return model.observation(root, pid, samples, clocks, detail=describe)


def decision(processes):
    result = model.decision(processes)
    attributed = result['warm_observer_gate'] and all(
        .90 <= v <= 1.10 for pair in result['observed_over_clean'][0].values() for v in pair)
    first = processes[1]['module_timeline']
    qsa = first['metadata']['qsa_prefix']['request_0']['qsa_prefix']['interval_union_ns']
    total = first['intervals']['request_0']['zeModuleCreate']['interval_union_ns']
    gaps = [max(0, processes[i]['samples'][0]['prompt_ms'] - model.READ) for i in (0, 2)]
    require(0 <= qsa <= total, 'QSA module intervals exceed total module creation')
    return dict(result, first_overhead_qualified=attributed, first_qsa_ms=qsa / 1e6,
                first_total_module_ms=total / 1e6, clean_gap_ms=gaps,
                qsa_interval_could_cover_both_gaps=attributed and qsa > 0 and qsa / 1e6 >= max(gaps))


if __name__ == '__main__':
    experiment = model.experiment(variant=sys.modules[__name__])
    experiment.extra_sources = tuple(dict.fromkeys((*experiment.extra_sources, reference.THIS,
                                                   cache.THIS, timing.THIS, descriptors.THIS, aot_fixture.THIS)))
    model.clock.main(experiment)
