"""Build independently audited overlays on the measured dual-image engine."""

from dataclasses import dataclass
import fcntl
from functools import partial
from pathlib import Path
import shlex
import sys
from typing import Callable

sys.dont_write_bytecode = True
import dflash2_prefill_dual_aot_speed as timing
from sycl import dflash2_primary_foundation_proof as foundation


parent = timing.build
bank, builder, legacy, validation, require = parent.bank, parent.builder, parent.legacy, parent.validation, parent.require
KEY = 'dflash2_prefill_rank_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
TREE = ROOT / 'source'
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
BEFORE = 'c3f88e81c'
PATCH = 'b86fe6bd068dc34f67e923fba02e0ddd2026d333'
HOST_SOURCE = 'tests/sycl/moe_rank_census_host.cpp'
HOST_TARGET = 'sycl_moe_rank_census_host_test'
OVERLAYS = {
    'cmake/sycl_backend.cmake': '73fed0a2e98b506e6769032331ce955630f053c2cfe8042d7ba575c517d85c03',
    'include/strata/prefill/moe_upload_census.hpp': '5744684bfa666292789d374c1b211847e0058b6fb627db82587e4ae5c4240b64',
    'src/prefill/layer_major.inc': '569d0eba0e30c4c6fa6a45441879472430ea33a6b61cb0f14d987a85a6ae1e43',
    'src/prefill/moe_window.inc': '45f9a899d9deca508db3271d1500d94f577f4e9993888adc2707c8cc66207c7b',
    'src/prefill/prefill.cpp': '6f696fe658ee50b4f23e528011d6e6e806415a6d7ad7cd11ddf345155ab360ce',
    HOST_SOURCE: '3c3773bbbb72c1a53f77a25ec99e944b4578f4d271ea617bcb32487bff4334bf',
}


@dataclass(frozen=True)
class OverlayBuild:
    key: str
    before: str
    patch: str
    overlays: dict[str, str]
    host_source: str
    host_target: str
    host_label: str
    host_success: str
    projection_key: str
    scope: str
    retention: str
    extra_controllers: tuple[str, ...] = ()
    evidence: Callable[[dict[str, str], str], dict[str, str]] | None = None

    @property
    def root(self):
        return bank.B / self.key.replace('_', '-')

    @property
    def tree(self):
        return self.root / 'source'


RANK = OverlayBuild(KEY, BEFORE, PATCH, OVERLAYS, HOST_SOURCE, HOST_TARGET, 'rank_host',
                    'MoE rank census host controls passed:', 'rank_observer_overlays',
                    'Collect prompt expert frequencies on the measured JIT request route.',
                    'Keep this diagnostic build through the two-workload rank replay. '
                    'Preserve the two serving references and retire the diagnostic after the replay.')


def donor_source(measured, receipt):
    repaired = parent.previous.repaired
    observer = repaired.observer
    tap = observer.parent
    merge = tap.overlay.merge_delta
    # Recover closed ancestors from their source and receipts. Their retired
    # checkout and binary directories are outside this diagnostic's inputs.
    base = receipt(tap.overlay.build.primary.ROOT, tap.overlay.build.primary.KEY)
    require(base['native_source_commit'] == tap.overlay.BASE, 'the mode16 donor revision changed')
    payload = dict(bank.stage.source.blobs(bank.P, base['native_source_commit'], base['source_files']))
    require(bank.stage.hashed(payload) == base['source_files'], 'recover the exact primary source from Git')
    overlays, patches = tap.overlay.two_pass_sources(payload)
    payload.update(overlays)
    two_pass = receipt(tap.overlay.TWO_PASS_BUILD_ROOT, tap.overlay.TWO_PASS_BUILD_KEY)
    require(list(patches) == two_pass['native_deltas'] and bank.stage.hashed(payload) == two_pass['source_files'],
            'two-pass source or patch order changed')
    payload[tap.UNIT] = tap.project(payload)
    require(bank.stage.hashed(payload) == receipt(tap.ROOT, tap.KEY)['source_files'], 'tap source changed')
    for patch, files, stage in ((observer.PATCH, observer.CHANGED, observer),
                                (repaired.PATCH, (repaired.UNIT,), repaired)):
        for path in files:
            payload[path] = merge(payload[path], path, patch + '^', patch)
        require(bank.stage.hashed(payload) == receipt(stage.ROOT, stage.KEY)['source_files'],
                'ancestor source changed: ' + patch)
    payload = parent.previous.projected_source(payload)
    require(bank.stage.hashed(payload) == receipt(parent.previous.ROOT, parent.previous.KEY)['source_files'],
            'AOT ancestor source changed')
    for path in parent.OVERLAYS:
        payload[path] = merge(payload[path], path, parent.PATCH + '^', parent.PATCH)
    require(bank.stage.hashed(payload) == measured['source_files'], 'recover the exact dual-image source from Git')
    return payload


def inputs(revision, variant=RANK):
    measured, _, digest, _ = timing.measured_receipts()
    historical = validation.committed(bank.RESULT)

    def receipt(root, key):
        row = bank.previous.read(root / 'record.json')
        require(legacy.retained.closed(row, 'built') and builder.compact(row) == historical[key],
                'build receipt changed: ' + key)
        return row

    payload = donor_source(measured, receipt)
    native, _ = foundation.historical_foundation(expected=measured['foundation'])
    require(native['external_inputs'] == measured['external_inputs']
            and all(bank.sha(p) == h for p, h in measured['build_tools'].items())
            and all(bank.sha(Path(pin['root']) / p) == h
                    for pin in native['dependencies'] for p, h in pin['source_sha256'].items()),
            'compiler inputs and dependencies changed')
    repaired = parent.previous.repaired
    observer = repaired.observer
    tap = observer.parent
    merge = tap.overlay.merge_delta
    projected = {}
    for path in variant.overlays:
        if path == variant.host_source and path not in payload:
            projected[path] = validation.git('show', f'{variant.patch}:{path}')
            continue
        before = payload[path]
        after = merge(before, path, variant.before, variant.patch)
        require(after != before and merge(after, path, variant.patch, variant.before) == before,
                'overlay does not reverse: ' + path)
        projected[path] = after
    require(bank.stage.hashed(projected) == variant.overlays, 'the audited source projection changed')
    controller_paths = (THIS, timing.THIS, parent.THIS, parent.previous.THIS, legacy.THIS,
                        repaired.THIS, observer.THIS, tap.THIS, tap.overlay.THIS,
                        'bench/sycl/prefill_sweep_check.py', 'bench/sycl/dflash2_primary_foundation_proof.py',
                        *variant.extra_controllers)
    controllers = {p: validation.git('show', f'{revision}:{p}') for p in controller_paths}
    require(all((bank.P / p).read_bytes() == raw for p, raw in controllers.items()),
            'commit the exact build controllers first')
    old, new = str(parent.ROOT), str(variant.root)
    recipe = measured['recipe']
    command = [arg.replace(old, new) for arg in recipe['configure']]
    require(command[2:5] == [str(variant.tree), '-B', str(variant.root / 'build')],
            'unexpected build recipe relocation')
    fields = {k: measured[k] for k in ('driver', 'foundation', 'external_inputs', 'build_tools')}
    projection = dict(measured['projection'], **{variant.projection_key: variant.overlays})
    if variant.evidence:
        projection.update(variant.evidence(measured['binaries']['strata'], digest))
    fields.update(source_commit=revision, native_source_commit=variant.patch,
                  native_base_commit=measured['native_source_commit'],
                  base_binary=measured['binaries']['strata'], base_build_sha256=digest,
                  source_files=measured['source_files'] | variant.overlays,
                  controller_sources=bank.stage.hashed(controllers),
                  recipe=dict(configure=command, targets=[*recipe['targets'], variant.host_target],
                              environment={k: value.replace(old, new) for k, value in recipe['environment'].items()}),
                  projection=projection)
    require(bank.stage.hashed(payload | projected) == fields['source_files'], 'another native input changed')
    return fields, payload | projected, native, measured


def check(row, committed=True, *, variant=RANK):
    if committed:
        require(builder.compact(row) == validation.committed(bank.RESULT, (variant.key,)),
                'commit the exact build stage first')
    fields, _, native, measured = inputs(row['source_commit'], variant)
    tree = variant.tree
    require(all(row[k] == v for k, v in fields.items()) and row['driver'] == builder.guards.driver_guard()
            and {p.relative_to(tree).as_posix() for p in tree.rglob('*') if p.is_file()} == row['source_files'].keys()
            and all(bank.sha(tree / p) == h for p, h in row['source_files'].items())
            and all(bank.sha(p) == h for p, h in row.get('configured_files', {}).items()),
            'build source, configuration or driver changed')
    if row['stage'] in ('configured', 'built'):
        def commands(root):
            return {x['output']: shlex.split(x['command'].replace(str(root), str(variant.root)))
                    for x in bank.previous.read(root / 'build' / 'compile_commands.json')}
        original, current = commands(parent.ROOT), commands(variant.root)
        host_object = f'CMakeFiles/{variant.host_target}.dir/{variant.host_source}.o'
        host = current[host_object]
        if host_object not in original:
            current.pop(host_object)
        require(current == original and str(tree / variant.host_source) in host,
                'compile commands changed beyond the declared host fixture')
    if row['stage'] == 'built':
        actual = row['actual_inputs']
        require(not actual['partial_archive_reuse'] and actual['uncovered'] == 0
                and actual['fresh_objects'] == measured['actual_inputs']['fresh_objects'] + 1
                and all(actual['compiled'].get(str(tree / name)) == digest
                        for name, digest in variant.overlays.items() if not name.endswith('.cmake'))
                and all(bank.sha(p) == h for group in bank.previous.ACTUAL for p, h in actual[group].items())
                and set(row['binaries']) == set(fields['recipe']['targets'])
                and all(bank.sha(item['path']) == item['sha256'] for item in row['binaries'].values()),
                'require the coherent native rebuild and same-build host fixture')
    return native


def host(variant):
    root = variant.root
    row = bank.previous.read(root / 'record.json')
    require(legacy.retained.closed(row, 'built') and variant.host_label not in row,
            'require one built host fixture run')
    check(row, variant=variant)
    owner = builder.ownership.Owner(root / 'host', lambda: bank.stage.write(root / 'host_ownership.json', owner.commands))
    result = dict(passed=False)
    try:
        binary = row['binaries'][variant.host_target]
        entry, out, err = owner.run(variant.host_label.replace('_', '-'), [binary['path']],
                                    row['recipe']['environment'], variant.tree,
                                    wall=30, cpu=30, rss_cap=1 << 30, text_cap=256 << 10,
                                    file_cap=1 << 20, total_cap=2 << 20)
        require(builder.ownership.closed(entry) and entry['exit_code'] == 0 and not err.read_bytes()
                and out.read_text().startswith(variant.host_success)
                and bank.sha(binary['path']) == binary['sha256'], 'host control failed')
        result.update(passed=True, binary=binary, exit_code=0)
    except BaseException as error:
        result['error'] = str(error)
        raise
    finally:
        row[variant.host_label] = result
        row['commands'] += owner.commands
        row['active'] = owner.active is not None
        row['ownership_closed'] = not row['active'] and all(builder.ownership.closed(x) for x in row['commands'])
        legacy.save(row)


def main(variant):
    action, = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('prepare', 'configure', 'compile', 'host'),
            'select a pinned build stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        legacy.KEY, legacy.ROOT, legacy.TREE = variant.key, variant.root, variant.tree
        legacy.inputs = partial(inputs, variant=variant)
        legacy.check = partial(check, variant=variant)
        builder.KEY, builder.ROOT = variant.key, variant.root
        builder.check, builder.save = legacy.check, legacy.save
        if action == 'prepare':
            legacy.prepare(scope=variant.scope, retention=variant.retention)
        elif action == 'host':
            host(variant)
        else:
            row = bank.previous.read(variant.root / 'record.json')
            builder.TARGETS = row['recipe']['targets']
            builder.execute(action)


if __name__ == '__main__':
    main(RANK)
