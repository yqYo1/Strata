#!/usr/bin/env python3
"""Recover the retired ordinary-graph fixture for the device-only trace check."""

import fcntl
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import build_compat_profile as fixture


P, B, RESULT = fixture.P, fixture.B, fixture.RESULT
ROOT = B / 'compat-profile-device-fixture-v1'
TREE = ROOT / 'source'
KEY = 'compat_profile_device_fixture_v1'
ORIGINAL_EVIDENCE = '4d1528859a8dd65fb5b63fe3a5c3965516505e80'
require, signature = fixture.require, fixture.signature


def plan():
    original = json.loads(fixture.source.git(P, 'show', ORIGINAL_EVIDENCE + ':' +
                                            str(RESULT.relative_to(P))))[fixture.KEY]
    require(original['passed'] and original['complete'] and original['ownership_closed'] and
            original['actual_inputs']['translation_units'] == list(fixture.UNITS) and
            original['actual_inputs']['uncovered'] == 0, 'original fixture build did not qualify')
    receipt = original['selected_native']['record']
    require(fixture.digest(receipt['path']) == receipt['sha256'], 'original native recipe receipt changed')
    native = json.loads(Path(receipt['path']).read_text())
    require(native['project']['revision'] == original['selected_native']['source_commit'],
            'original native recipe source differs')
    runtime = {n: value for n, value in native['project']['source_sha256'].items()
               if n.startswith(('src/sycl/', 'include/strata/sycl/'))}
    require(dict(files=len(runtime), sha256=signature(runtime)) == original['selected_native']['runtime_sources'],
            'original selected runtime inventory differs')
    selected = dict(original['selected_native'], runtime_sources=runtime)

    old_root = Path(original['binary']['path']).parent.parent
    old_source = original['project']['root']
    old_env = {k: v.replace(str(Path(receipt['path']).parent), str(old_root))
               for k, v in native['recipe']['environment'].items()}
    require(signature(old_env) == original['build_environment_sha256'], 'original fixture build environment differs')
    recipe = dict(original['recipe'], environment={k: v.replace(str(old_root), str(ROOT))
                                                    for k, v in old_env.items()})
    recipe['configure'] = [v.replace(old_source, str(TREE)).replace(str(old_root), str(ROOT))
                           for v in recipe['configure']]
    require(recipe['configure'][2] == str(TREE) and recipe['configure'][4] == str(ROOT / 'build') and
            recipe['targets'] == recipe['build_targets'] == [fixture.TARGET] and
            not recipe['environment'].get('LD_PRELOAD'), 'isolated fixture-only build recipe required')
    require([{k: v for k, v in dep.items() if k != 'source_sha256'} for dep in native['dependencies']]
            == original['dependencies'], 'original dependency manifests differ')
    return dict(stage='prepared', historical=original, project=original['project'],
                dependencies=native['dependencies'], recipe=recipe, toolchain=original['toolchain'],
                external_inputs=original['external_inputs'], collector=original['collector'],
                fallbacks={}, selected_native=selected, commands=[],
                passed=False, complete=False, active=False, ownership_closed=True,
                consumer='Device-only collector capability on the guarded ordinary compatibility adapter.')


def compact(row):
    out = fixture.compact({k: v for k, v in row.items() if k not in ('historical', 'controller')})
    out['controller'] = {k: v for k, v in row['controller'].items() if k != 'source_sha256'}
    out['historical_evidence'] = dict(commit=ORIGINAL_EVIDENCE, key=fixture.KEY,
                                      binary_sha256=row['historical']['binary']['sha256'])
    return out


def save(row):
    fixture.write(ROOT / 'record.json', row)
    data = json.loads(RESULT.read_text())
    data[KEY] = compact(row)
    fixture.write(RESULT, data)


def check(row, committed=True):
    if committed:
        require(fixture.feature.validation.committed(RESULT, (KEY,)) == compact(row),
                'commit the exact recovery plan before building')
    original = plan()
    for key in ('historical', 'dependencies', 'recipe', 'toolchain', 'external_inputs',
                'collector', 'fallbacks', 'selected_native'):
        require(row[key] == original[key], 'recovery input differs: ' + key)
    project = row['project']
    require(project['revision'] == original['project']['revision'] and project['root'] == str(TREE) and
            fixture.source.git(TREE, 'rev-parse', 'HEAD').decode().strip() == project['revision'],
            'isolated checkout changed')
    old = fixture.source.pin(TREE, original['project']['prefixes'])
    require(all(old[k] == original['project'][k] for k in ('revision', 'count', 'aggregate_sha256')) and
            all(project['source_sha256'].get(n) == value for n, value in old['source_sha256'].items()),
            'historical source set does not match the original fixture build')
    for pin in (project, row['controller'], *row['dependencies']):
        require(len(pin['source_sha256']) == pin['count'] and
                signature(pin['source_sha256']) == pin['aggregate_sha256'], 'source inventory differs')
    controller = row['controller']
    if row['stage'] == 'built' and row['passed'] and row['complete'] and row['ownership_closed']:
        require({n: hashlib.sha256(data).hexdigest() for n, data in fixture.source.blobs(
                    P, controller['revision'], controller['source_sha256'])} == controller['source_sha256'],
                'original closed-build controller unavailable in Git')
        fixture.build.check_inputs(row)
    else:
        fixture.build.check_inputs(dict(row, dependencies=[*row['dependencies'], controller]))


def prepare():
    require(not ROOT.exists() and KEY not in fixture.feature.validation.committed(RESULT),
            'fresh recovery root and result required')
    row = plan()
    fixture.source.git(P, 'merge-base', '--is-ancestor', row['project']['revision'], 'origin/feature/sycl')
    row['controller'] = fixture.source.pin(P, ['tools/sycl'])
    ROOT.mkdir(mode=0o700)
    for name in ('tmp', 'cache'):
        (ROOT / name).mkdir(mode=0o700)
    fixture.source.git(P, 'worktree', 'add', '--detach', str(TREE), row['project']['revision'])
    # CMake can consult the vendored manifest during configure even though the
    # original four compiled units did not include those files.
    row['project'] = fixture.source.pin(TREE, [*row['project']['prefixes'], 'third_party'])
    check(row, committed=False)
    save(row)
    print('Recovered fixture plan ready to commit; no executable was built.', flush=True)


if __name__ == '__main__':
    require(sys.argv[1:] in (['prepare'], ['build']), 'recover_compat_profile.py prepare|build')
    with (B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fixture.feature.guards.no_model_owners([])
        if sys.argv[1] == 'prepare':
            prepare()
        else:
            fixture.compile_fixture(ROOT, check, save)
