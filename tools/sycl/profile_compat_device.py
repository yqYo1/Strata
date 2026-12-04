#!/usr/bin/env python3
"""Qualify the device-only observer on the recovered ordinary graph fixture."""

import fcntl
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import build_indexed_collector as collector
import compat_device_trace as reader
import profile_compat_exec as active
import recover_compat_profile as recovered


P, B, RESULT = active.P, active.B, active.RESULT
ROOT = B / 'compat-profile-device-v1'
KEY = 'compat_profile_device_v1'
HOST_REVISION = 'acb33706d'
HOST_PATHS = ('tools/sycl/compat_device_trace.py', 'tools/test_compat_device_trace.py',
              'tools/sycl/decode_window_trace.py', 'tools/sycl/request_profile_reader.py')
require, digest, write = active.require, active.digest, active.write
adapter = active.adapter


def basis():
    build = json.loads((recovered.ROOT / 'record.json').read_text())
    recovered.check(build)
    require(build['stage'] == 'built' and build['passed'] and build['complete'] and
            build['ownership_closed'] and not build['active'], 'closed recovered fixture build required')
    binary, actual = build['binary'], build['actual_inputs']
    require(all(digest(item['path']) == item['sha256'] for item in (binary, actual)) and
            Path(binary['path']).stat().st_size == binary['bytes'] and actual['uncovered'] == 0 and
            actual['translation_units'] == list(recovered.fixture.UNITS), 'fixture ELF/census differs')
    census = json.loads(Path(actual['path']).read_text())
    require(all(digest(p) == value for group in ('compiled', 'generated', 'links')
                for p, value in census[group].items()), 'recovered compiler/link input changed')

    require(all((P / path).read_bytes() == recovered.fixture.source.git(P, 'show', HOST_REVISION + ':' + path)
                for path in HOST_PATHS), 'device trace reader differs from the six tested host controls')
    seed = json.loads((active.ROOT / 'record.json').read_text())
    require(active.compact(seed) == adapter.validation.committed(RESULT, (active.KEY,)) and
            seed['stage'] == 'closed' and seed['passed'] and seed['ownership_closed'] and
            seed['outcome']['trace']['whole_kernels'] == 8 and seed['outcome']['trace']['whole_copies'] == 5,
            'prior active collector control differs')

    assets = adapter.profile.collector_assets(adapter.validation.committed(RESULT))
    official = adapter.validation.committed(collector.RESULT, (collector.KEY,))
    require(assets == build['collector'] == seed['assets'] and official['official_revision'] == reader.PTI_REVISION,
            'pinned fixture collector or PTI revision differs')
    probe, reuse = adapter.feature.current_probe()
    manifest = seed['runtime_manifest']
    require(probe == seed['native_validation_probe'] and reuse == seed['runtime_reuse'] and
            digest(manifest['path']) == manifest['sha256'] and
            json.loads(Path(manifest['path']).read_text()) == seed['runtime_files'] and
            all(digest(p) == value for p, value in seed['runtime_files'].items()), 'runtime proof differs')
    require(adapter.guards.driver_guard() == seed['driver'] and
            Path('/proc/sys/kernel/random/boot_id').read_text().strip() == seed['boot'], 'boot/driver changed')
    env = {k: v.replace(str(active.ROOT), str(ROOT)) for k, v in seed['environment'].items()
           if not k.startswith('UNITRACE_')}
    env.update(UNITRACE_ChromeDeviceLogging='1', UNITRACE_ChromeEventBufferSize='128')
    return dict(binary=binary, actual_inputs=actual, assets=assets,
                native_validation_probe=probe, runtime_reuse=reuse, environment=env,
                runtime_manifest=manifest, runtime_files=seed['runtime_files'], boot=seed['boot'], driver=seed['driver'],
                host=dict(passed=True, tests=6, skipped=0, source_commit=HOST_REVISION),
                pti_revision=official['official_revision'])


def save(row):
    write(ROOT / 'record.json', row)
    data = json.loads(RESULT.read_text())
    data[KEY] = active.compact(row)
    write(RESULT, data)


def check(row):
    require(adapter.validation.committed(RESULT, (KEY,)) == active.compact(row),
            'commit the exact device-only fixture plan/result')
    for key, value in basis().items():
        require(row[key] == value, 'device-only fixture input differs: ' + key)
    live = adapter.source.pin(P, ['tools/sycl'])
    require({k: v for k, v in live.items() if k != 'revision'} ==
            {k: v for k, v in row['source'].items() if k != 'revision'} and
            all((P / n).read_bytes() == data for n, data in adapter.source.blobs(
                P, row['source']['revision'], row['source']['source_sha256'])),
            'device-only fixture controller sources differ')
    profile = row['profile']
    require(profile['mode'] == 'aggregate' and all(profile[k] == v for k, v in row['assets'].items()) and
            profile['session'].startswith('StrataPrefill') and profile['environment'] ==
            dict(UNITRACE_SystemTime='1', UNITRACE_FollowChildProcess='1',
                 UNITRACE_TraceOutputDir=str(ROOT / 'trace'), LD_DEBUG='libs'), 'device-only profile plan differs')


def prepare():
    require(not ROOT.exists() and KEY not in adapter.validation.committed(RESULT), 'fresh device-only plan required')
    row = basis()
    row.update(stage='ready', source=adapter.source.pin(P, ['tools/sycl']),
               profile=dict(adapter.profile.profiling(ROOT, row['assets']), mode='aggregate'),
               outcome=None, active=False, ownership_closed=True, passed=False, complete=False,
               budget=adapter.DEVICE_BUDGET, whole_bytes=128 << 20,
               acceptance='One owned process. Active device-only collection from exec through flush, five drained RAW gates, '
                          'eight kernels and five copies in order, guarded numerical results, quiet validation and clean closure.',
               limits='Fixture capability only. Model coverage, profiler overhead and hardware saturation remain open.')
    ROOT.mkdir(mode=0o700)
    for name in ('tmp', 'cache', 'trace'):
        (ROOT / name).mkdir(mode=0o700)
    save(row)
    print('Device-only fixture plan ready to commit.', flush=True)


if __name__ == '__main__':
    require(sys.argv[1:] in (['prepare'], ['check']), 'profile_compat_device.py prepare|check')
    with (B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        adapter.guards.no_model_owners([])
        if sys.argv[1] == 'prepare':
            prepare()
        else:
            active.check(ROOT, check, save, device_only=True)
