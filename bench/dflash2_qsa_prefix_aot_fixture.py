"""Qualify the B570 prefill-prefix image with the same-build numerical fixture."""

import fcntl
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import dflash2_prefill_module_probe as probe
import dflash2_qsa_prefix_aot_build as build

bank, builder, require = probe.bank, probe.builder, probe.require
KEY = 'dflash2_qsa_prefix_aot_fixture_v2'
ROOT = bank.B / KEY.replace('_', '-')
ARM = 'trace'
TARGET = 'sycl_qsa_bf16_prefix_ordered_exp_test'
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
EXTENDED = (
    'case explicit_duplicate_ids=PASS aliased_physical_pages=PASS first_later_KV_diagnostics=PASS status=PASS',
    'case positive_logical_page_overflow=PASS status=PASS',
    'case state_admission_rejections=9 status=PASS',
)
SMOKE_PREFIXES = ('case ',) * (6 + len(EXTENDED))
SMOKE_SCOPE = ('Two ordered-exp smoke cases with exact FP32 state, prefix33 bits, guards, live providers, '
               'measured kernel names on native modules, bounded execution and no fresh Xe fault.')


def historical_collector(base):
    collector = probe.metadata_build
    dossier = probe.pti.committed_json(probe.pti.RESULT, bank.P)
    historical = json.loads(probe.pti.blob(bank.P, probe.METADATA_BUILD, str(probe.pti.RESULT.relative_to(bank.P))))
    receipt = dossier[collector.KEY]
    require(receipt == historical[collector.KEY] == bank.previous.read(collector.ROOT / 'record.json')
            and receipt['stage'] == 'built' and receipt['passed'] and receipt['ownership_closed']
            and not receipt['active'], 'the closed collector build receipt changed')
    plan, artifacts = receipt['plan'], receipt['artifacts']
    reference = probe.validation.committed(bank.RESULT, (build.measured.KEY,))['collector_proof']
    pins = plan['source_inputs']
    source = dict(bank.stage.source.blobs(bank.P, plan['source_commit'], pins))
    require(bank.stage.hashed(source) == pins and plan['original_collector']['artifacts'] == base['tools']
            and all(bank.sha(collector.ROOT / name) == h for name, h in plan['generated'].items())
            and all(bank.sha(item['path']) == item['sha256'] and Path(item['path']).stat().st_size == item['bytes']
                    for item in artifacts.values())
            and reference['tools'] == artifacts and reference['build_sha256'] == bank.signature(receipt),
            'the original collector sources, generated inputs, executables or prior use differ')
    return dict(base, tools=artifacts, metadata_build_sha256=reference['build_sha256'])


def fixture_inputs():
    row = bank.previous.read(build.ROOT / 'record.json')
    require(build.retained.closed(row, 'built'), 'a coherent QSA AOT build is required')
    build.check(row)
    base = historical_collector(probe.basis())
    expected = row['projection']['attribution']['first_longest_module']['kernel_names']
    kernels = sorted(x['name'] for x in expected if not x['truncated'])
    require(kernels and all('prefix_batch_impl' in name for name in kernels)
            and base['build_sha256'] == row['base_build_sha256'] and base['driver'] == row['driver'],
            'the retained kernel identity or runtime differs')
    return dict(base, fixture=row['binaries'][TARGET], reference_build_sha256=base['build_sha256'],
                build_sha256=bank.signature(builder.compact(row)), native_source_commit=row['native_source_commit'],
                expected_prefix_kernels=kernels)


def command(row):
    argv, env = probe.launch(row, ARM, host_only=True, campaign=ROOT)
    argv[-1] = '--smoke'
    env['STRATA_TEST_MAIN_GATES'] = '1'
    return argv, env


def prepare(*, scope=SMOKE_SCOPE):
    require(not ROOT.exists() and KEY not in probe.pti.committed_json(probe.pti.RESULT, bank.P),
            'one fresh prefix fixture plan required')
    revision = probe.validation.git('rev-parse', 'HEAD').decode().strip()
    sources = probe.source_pins(revision)
    require(THIS in sources and all(bank.sha(bank.P / p) == h for p, h in sources.items()),
            'commit the exact fixture controller and its readers')
    row = dict(fixture_inputs(), stage='prepared', source_commit=revision, sources=sources, outcomes=[],
               budgets=probe.LIMITS, active=False, ownership_closed=True, complete=False, passed=False,
               scope=scope)
    argv, env = command(row)
    row['launch'] = {'argv': argv, 'environment_sha256': bank.signature(env)}
    for part in ('tmp', 'cache', 'trace'):
        (ROOT / ARM / part).mkdir(parents=True, mode=0o700)
    probe.save(row, ROOT, KEY)


def coverage(text):
    lines = text.splitlines()
    states = [s for s in lines if s.startswith('case exact_FP32_online_state=PASS real_padded_heads=PASS state_guards=PASS ')]
    comparisons = [s for s in lines if s.startswith('case exact_prefix33_bits=PASS ')]
    checked = [s for s in lines if s.startswith('case cells=97 ') and
               s.endswith('packed_logical_prefix=PASS packed_guards=PASS guards=PASS inputs=PASS status=PASS')]
    require(len(states) == len(comparisons) == len(checked) == 2
            and {int(re.search(r'\bqueries=(\d+)\b', s)[1]) for s in comparisons} == {1, 3}
            and all(lines.count(s) == 1 for s in EXTENDED)
            and sum(s.startswith('fixture_status=PASS ') for s in lines) == 1,
            'ordered-exp smoke output lacks the two exact state and output comparisons')
    return {'cases': 2, 'query_counts': [1, 3], 'exact_prefix33_bits': True, 'exact_FP32_state': True,
            'extended_boundary_checks': True}


def modules(root, pid, begin, end, errors, expected, *, identity=str):
    trace, = (root / 'trace').glob('*.json')
    require(0 < trace.stat().st_size <= probe.LIMITS['file_cap'], 'one bounded prefix trace required')
    spans, count = probe.module_timeline.read_intervals(probe.reader.load_json(trace), pid, begin, end)
    records = probe.module_metadata.read(errors, pid, begin, end)
    probe.module_metadata.match(records, spans['zeModuleCreate'])
    summary = probe.module_metadata.summarize(records)
    require(summary['kernels'] == len(spans['zeKernelCreate']), 'descriptor kernel count differs')
    formats = {name: sorted({m['format'] for m in records for k in m['kernels'] if identity(k['name']) == name})
               for name in expected}
    other_prefix_formats = sorted({m['format'] for m in records for k in m['kernels']
                                   if 'prefix_batch_impl' in k['name'] and identity(k['name']) not in expected})
    return dict(summary, host_calls=count, formats=formats, other_prefix_formats=other_prefix_formats,
                sha256=bank.sha(trace), bytes=trace.stat().st_size)


def execute(*, prefixes=SMOKE_PREFIXES, module_format='native', before_cases=None):
    row = bank.previous.read(ROOT / 'record.json')
    previous = probe.validation.committed(probe.pti.RESULT, (KEY,))
    require(previous == probe.compact(row) and row['stage'] == 'prepared' and not row['outcomes']
            and not row['active'] and row['ownership_closed'] and row['budgets'] == probe.LIMITS,
            'commit the planned first Arc prefix check')
    require(row['sources'] == probe.source_pins(row['source_commit'])
            and all(bank.sha(bank.P / p) == h for p, h in row['sources'].items())
            and all(row[k] == v for k, v in fixture_inputs().items()),
            'the source, executable or measured module evidence differs')
    argv, env = command(row)
    root = ROOT / ARM
    require(row['launch'] == {'argv': argv, 'environment_sha256': bank.signature(env)}
            and not (root / 'execution.json').exists(), 'changed or already used prefix fixture plan')
    journal = subprocess.check_output(['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'],
                                      text=True, timeout=15)
    cursor, = [line.removeprefix('-- cursor: ') for line in journal.splitlines() if line.startswith('-- cursor: ')]
    outcome = {'host_probe_accepted': False}
    owner = builder.ownership.Owner(root / 'owned', lambda: bank.stage.write(
        root / 'execution.json', {'active': bool(owner.active), 'commands': owner.commands}))

    def interact(io, entry):
        require(io.line(20) == 'QSA_BF16_READY before-runtime', 'missing initial fixture gate')
        io.send(b'X')
        device = io.line(30)
        require(device.startswith('device=') and 'B570' in device and
                io.line(10) == 'QSA_BF16_READY runtime-ready', 'expected the Arc B570')
        outcome['providers'] = probe.mapped_providers(entry['pid'], row, env, ARM)
        io.send(b'X')
        if before_cases is not None:
            outcome['case_phase'] = before_cases(io)
        for prefix in prefixes:
            require(io.line(30).startswith(prefix), 'unexpected numerical fixture protocol')
        require(io.line(20) == 'QSA_BF16_READY after-cleanup', 'missing teardown gate')
        io.send(b'X')
        require(io.line(10).startswith('fixture_status=PASS '), 'incomplete fixture')
        io.exit(20)

    try:
        begin = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
        item, out, err = owner.run(ARM, argv, env, root, interaction=interact, **row['budgets'])
        end = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
        outcome['native_exit_code'] = item['exit_code']
        require(builder.ownership.closed(item) and item['exit_code'] == 0, 'prefix fixture or owned process failed')
        errors = err.read_text()
        checked = probe.validation.preload_evidence(errors, item['pid'])
        layer = root / 'validation.log'
        require(checked['loader'] == row['native_validation_probe']['loader']['path']
                and 'urEnqueueKernelLaunch' in errors and (not layer.exists() or not layer.stat().st_size)
                and not re.search(r'(?i)lost events|dropped events|trace.{0,16}overflow', errors),
                'validation or trace collection was incomplete')
        probe.primary.device.diagnostics.diagnostics(errors, item['pid'])
        outcome.update(coverage=coverage(out.read_text()), validation=checked,
                       capture_raw_ns=[begin, end])
        outcome['trace'] = modules(root, item['pid'], begin, end, errors, row['expected_prefix_kernels'])
        require(all(v == [module_format] for v in outcome['trace']['formats'].values()),
                'the measured prefix kernel did not use a ' + module_format + ' module')
        outcome['host_probe_accepted'] = True
    except Exception as error:
        outcome['error'] = repr(error)
        raise
    finally:
        probe.validation.finish(outcome, owner, cursor, row['boot'])
        outcome['passed'] &= outcome.get('driver_after') == row['driver']
        row['outcomes'].append(outcome)
        row.update(stage='closed' if outcome['passed'] else 'failed', passed=outcome['passed'],
                   complete=outcome['passed'], active=bool(owner.active), ownership_closed=outcome['ownership_closed'])
        probe.save(row, ROOT, KEY)
    require(outcome['passed'], outcome.get('error', 'prefix validation, driver or ownership check failed'))


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('prepare', 'run'),
            'use pinned Python and the declared prefix check')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        if action == 'prepare':
            prepare()
        else:
            execute()
