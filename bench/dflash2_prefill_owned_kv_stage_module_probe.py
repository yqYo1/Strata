"""Qualify the closed host-only module collector on the repaired B570 fixture."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_module_probe as original
import dflash2_prefill_owned_kv_stage_warmup as repaired
from dflash2_qsa_prefix_aot_fixture import historical_collector


bank, require = original.bank, original.require
validation, pti = original.validation, original.pti
KEY = 'dflash2_prefill_owned_kv_stage_module_probe_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
PLAN = dict(original.METADATA_PLAN,
            scope='Replay the 16-case numerical fixture on the repaired B570 image, '
                  'using the previously built host-only module descriptor collector.',
            limits='Qualifies the fixture and collector on this repaired build. '
                   'Serving attribution still needs matched clean and observed requests.')


def baseline(*, metadata):
    require(metadata, 'use the pinned host-only descriptor collector')
    native = repaired.build_reference()
    environment = original.primary.parameters(native, native['native_validation_probe'])
    prior = validation.committed(pti.RESULT, (original.METADATA_KEY,))
    reference = validation.committed(pti.RESULT, (original.HOST_KEY,))
    require(all(original.retained.closed(row, 'closed') and len(row['outcomes']) == 1
                and row['outcomes'][0]['coverage'] == {'cases': 16}
                and row['outcomes'][0]['passed'] and not row['outcomes'][0]['fresh_faults']
                for row in (prior, reference)), 'require both closed 16-case collector references')
    require(all(environment[k] == prior[k] == reference[k]
                for k in ('runtime_manifest', 'boot', 'driver', 'native_validation_probe')),
            'the fixture runtime, platform or validation differs')
    tools = pti.verify_tools(pti.committed_json(pti.RESULT, bank.P))['artifacts']
    collector = historical_collector({'tools': tools})
    require(prior['tools'] == collector['tools']
            and prior['metadata_build_sha256'] == collector['metadata_build_sha256'],
            'the previously qualified collector changed')
    fixture = native['binaries'][original.TARGET]
    require(fixture['sha256'] == bank.sha(fixture['path'])
            and Path(fixture['path']).stat().st_size == fixture['bytes'],
            'repaired fixture executable changed')
    return dict(environment, fixture=fixture, level_zero_driver=prior['level_zero_driver'],
                tools=collector['tools'], metadata_build_sha256=collector['metadata_build_sha256'],
                historical_descriptor_fixture_sha256=bank.signature(prior))


def experiment(variant=None):
    variant = variant or sys.modules[__name__]
    probe = repaired.basis.core.source.device.load_module('repaired_module_probe', original.__file__)
    probe.THIS, probe.basis = variant.THIS, variant.baseline
    probe.METADATA_ROOT, probe.METADATA_KEY, probe.METADATA_PLAN = variant.ROOT, variant.KEY, variant.PLAN
    probe.HOST_KEY = getattr(variant, 'REFERENCE_KEY', original.HOST_KEY)
    return probe


def prepare(probe):
    dossier = pti.committed_json(pti.RESULT, bank.P)
    key, root = probe.METADATA_KEY, probe.METADATA_ROOT
    require(key not in dossier and not root.exists(), 'fresh repaired module probe required')
    reference = dossier[probe.HOST_KEY]
    revision = validation.git('rev-parse', 'HEAD').decode().strip()
    row = dict(probe.basis(metadata=True), stage='prepared', source_commit=revision,
               sources=probe.source_pins(revision), plan=probe.METADATA_PLAN, budgets=probe.LIMITS,
               outcomes=[], active=False, ownership_closed=True, complete=False, passed=False,
               reference_sha256=bank.signature(reference),
               reference_coverage=reference['outcomes'][0]['coverage'])
    require(all(bank.sha(bank.P / name) == h for name, h in row['sources'].items()),
            'commit the repaired probe sources before preparing')
    argv, env = probe.launch(row, 'trace', host_only=True, campaign=root)
    row['launches'] = {'trace': dict(argv=argv, environment_sha256=bank.signature(env))}
    for name in ('tmp', 'cache', 'trace'):
        (root / 'trace' / name).mkdir(mode=0o700, parents=True)
    probe.save(row, root, key)


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == repaired.basis.reference.model.PYTHON and action in ('prepare', 'trace'),
            'use the pinned Python and a declared repaired probe stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        repaired.bank.builder.guards.no_model_owners([])
        probe = experiment()
        if action == 'prepare':
            prepare(probe)
        else:
            probe.execute('trace', host_only=True, metadata=True)
