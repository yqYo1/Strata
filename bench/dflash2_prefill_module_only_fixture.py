"""Qualify the filtered module collector on the repaired Arc DFlash2 fixture."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_owned_kv_stage_module_probe as repaired
import build_module_only_collector as collector


bank, require, pti = repaired.bank, repaired.require, repaired.pti
KEY = 'dflash2_prefill_module_only_fixture_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
REFERENCE_KEY = repaired.KEY
PLAN = dict(repaired.PLAN,
            scope='Repeat the same repaired fixture with the filtered module API collector.',
            gates='Match all 16 cases and historical module-create and kernel-create counts. '
                  'Only the four selected Level Zero APIs may appear in the host trace. '
                  'Keep actual provider, RAW clock, teardown and Xe-fault checks.',
            limits='This fixture qualifies collection on the repaired build. The long-model '
                   'bracket must measure its own work, clocks and observer overhead.')


def reference(dossier):
    row = dossier[REFERENCE_KEY]
    outcome, = row['outcomes']
    require(repaired.original.retained.closed(row, 'closed')
            and outcome['coverage'] == {'cases': 16} and outcome['passed'] and not outcome['fresh_faults'],
            'require the previous closed repaired collector fixture')
    return row, outcome


def baseline(*, metadata):
    base = repaired.baseline(metadata=metadata)
    dossier = pti.committed_json(pti.RESULT, bank.P)
    row, _ = reference(dossier)
    tool = collector.built(dossier)
    require(all(row[k] == base[k] for k in ('native_source_commit', 'build_sha256', 'fixture', 'boot',
                                            'driver', 'level_zero_driver', 'runtime_manifest', 'tools'))
            and tool['plan']['reference_collector_sha256'] == base['tools']['libunitrace_tool.so']['sha256'],
            'repaired fixture and previous collector identities differ')
    return dict(base, tools=tool['artifacts'], metadata_build_sha256=bank.signature(tool))


def experiment():
    probe = repaired.experiment(sys.modules[__name__])
    traced_session = probe.traced_session

    def trace(root, pid, begin, end, *, host_only, metadata_log):
        outcome = traced_session(root, pid, begin, end, host_only=host_only, metadata_log=metadata_log)
        file, = (root / 'trace').glob('*.json')
        calls = [event['name'] for event in probe.reader.load_json(file)['traceEvents']
                 if event.get('cat') == 'cpu_op']
        allowed = {'ze' + api for api in collector.APIS}
        _, old = reference(pti.committed_json(pti.RESULT, bank.P))
        require(set(calls) <= allowed and len(calls) == outcome['host_calls'] < old['trace']['host_calls']
                and outcome['bytes'] < old['trace']['bytes']
                and all(outcome['module_apis'][api]['calls'] == old['trace']['module_apis'][api]['calls']
                        for api in ('zeModuleCreate', 'zeKernelCreate')),
                'filtered trace changed the module/kernel counts or included another Level Zero API')
        return dict(outcome, selected_apis=sorted(set(calls)))

    probe.traced_session = trace
    return probe


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == repaired.repaired.basis.reference.model.PYTHON and action in ('prepare', 'trace'),
            'use the pinned Python and a declared module-only fixture stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        repaired.repaired.bank.builder.guards.no_model_owners([])
        probe = experiment()
        if action == 'prepare':
            repaired.prepare(probe)
        else:
            probe.execute('trace', host_only=True, metadata=True)
