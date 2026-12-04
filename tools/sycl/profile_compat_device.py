#!/usr/bin/env python3
"""Qualify the full or kernel-filtered observer on the recovered graph fixture."""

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
FILTERED_ROOT = B / 'compat-profile-device-filtered-v1'
FILTERED_KEY = 'compat_profile_device_filtered_v1'
SOURCE_PATHS = ['tools/sycl', 'tools/test_compat_device_trace.py']
require, digest, write = active.require, active.digest, active.write
adapter = active.adapter


def basis(included_kernel=None):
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

    if included_kernel is not None:
        unfiltered = adapter.validation.committed(RESULT, ('compat_profile_device_v1',))
        require(included_kernel == reader.PRODUCE and unfiltered['stage'] == 'closed'
                and unfiltered['passed'] and unfiltered['ownership_closed'] and not unfiltered['active']
                and unfiltered['binary'] == binary
                and unfiltered['outcome']['trace']['kernels'] == 8
                and unfiltered['outcome']['trace']['copies'] == 5,
                'require the passed unfiltered control on the same graph fixture')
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
    result = dict(binary=binary, actual_inputs=actual, assets=assets,
                  native_validation_probe=probe, runtime_reuse=reuse, environment=env,
                  runtime_manifest=manifest, runtime_files=seed['runtime_files'], boot=seed['boot'], driver=seed['driver'],
                  pti_revision=official['official_revision'])
    if included_kernel is not None:
        env['UNITRACE_IncludeKernels'] = included_kernel
        result.update(included_kernel=included_kernel, unfiltered_sha256=active.signature(unfiltered))
    return result


def save(row):
    write(ROOT / 'record.json', row)
    data = json.loads(RESULT.read_text())
    data[KEY] = active.compact(row)
    write(RESULT, data)


def check(row):
    require(adapter.validation.committed(RESULT, (KEY,)) == active.compact(row),
            'commit the exact device-only fixture plan/result')
    included_kernel = reader.PRODUCE if KEY == FILTERED_KEY else None
    require(row.get('included_kernel') == included_kernel, 'fixture filter differs from its committed mode')
    for key, value in basis(included_kernel).items():
        require(row[key] == value, 'device-only fixture input differs: ' + key)
    if row['stage'] == 'ready':
        require(row['host'] == dict(passed=True, tests=8, skipped=0)
                and row['ownership_closed'] and not row['active'],
                'commit the closed current-source trace reader controls')
    live = adapter.source.pin(P, SOURCE_PATHS)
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


def prepare(included_kernel=None):
    require(not ROOT.exists() and KEY not in adapter.validation.committed(RESULT), 'fresh device-only plan required')
    row = basis(included_kernel)
    row.update(stage='prepared', host=None, source=adapter.source.pin(P, SOURCE_PATHS),
               profile=dict(adapter.profile.profiling(ROOT, row['assets']), mode='aggregate'),
               outcome=None, active=False, ownership_closed=True, passed=False, complete=False,
               budget=adapter.DEVICE_BUDGET, whole_bytes=128 << 20,
               acceptance='One owned process. Active device-only collection from exec through flush, five drained RAW gates, '
                          'eight kernels and five copies in order, guarded numerical results, quiet validation and clean closure.',
               limits='Fixture capability only. Model coverage, profiler overhead and hardware saturation remain open.')
    if included_kernel is not None:
        row.update(acceptance='Run eight host controls, then one checked fixture with the produce kernel included. '
                              'Require four produce intervals, five copies, no consume or host calls, the same '
                              'guarded numerical result and normal GPU/process/collector closure.')
    ROOT.mkdir(mode=0o700)
    for name in ('tmp', 'cache', 'trace'):
        (ROOT / name).mkdir(mode=0o700)
    save(row)
    print('Device-only fixture plan ready to commit.', flush=True)


def host():
    row = json.loads((ROOT / 'record.json').read_text())
    check(row)
    require(row['stage'] == 'prepared' and row['host'] is None and not row['active'] and row['ownership_closed'],
            'prepare a fresh device-only plan first')
    owner = adapter.ownership.Owner(ROOT / 'host-owned')
    try:
        entry, out, err = owner.run('device-trace-host', [sys.executable, '-B', '-m', 'unittest', '-v',
            'tools.test_compat_device_trace'], row['environment'], P,
            wall=60, cpu=60, rss_cap=1 << 30, text_cap=1 << 20, file_cap=2 << 20, total_cap=8 << 20)
        output = out.read_text() + err.read_text()
        require(adapter.ownership.closed(entry) and entry['exit_code'] == 0
                and 'Ran 8 tests' in output and '\nOK\n' in output and 'skipped' not in output,
                'the eight fixture trace controls must pass')
        row.update(stage='ready', host=dict(passed=True, tests=8, skipped=0))
    except BaseException as error:
        row.update(stage='failed', host=dict(passed=False, error=repr(error)))
        raise
    finally:
        row.update(active=owner.active is not None,
                   ownership_closed=owner.active is None and all(adapter.ownership.closed(c) for c in owner.commands))
        save(row)
    print('Eight trace controls pass; commit before the device check.', flush=True)


if __name__ == '__main__':
    filtered = sys.argv[1:2] == ['--filtered']
    if filtered:
        del sys.argv[1]
        ROOT, KEY = FILTERED_ROOT, FILTERED_KEY
    require(len(sys.argv) == 2 and sys.argv[1] in ('prepare', 'host', 'check'), 'select a device fixture stage')
    with (B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        adapter.guards.no_model_owners([])
        if sys.argv[1] == 'prepare':
            prepare(reader.PRODUCE if filtered else None)
        elif sys.argv[1] == 'host':
            host()
        else:
            active.check(ROOT, check, save, device_only=True)
