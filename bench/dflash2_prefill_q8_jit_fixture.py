"""Compare direct-Q8 module reuse before and during the same smoke cases."""

import fcntl
import json
import math
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
import dflash2_prefill_dual_aot_fixture as prior_fixture
import dflash2_prefill_q8_jit_build as build
from dflash2_prefill_q8_value_build import FIXTURE as TARGET
from dflash2_primary_retained import closed
import prefill_qsa_groups as q8


bank, builder, probe, require = prior_fixture.bank, prior_fixture.builder, prior_fixture.probe, prior_fixture.require
legacy = prior_fixture.legacy
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
FAILED_PROTOCOL = '1f2a1c43858607b679bcd4159848cbed3ef41069'
FAILED_KEY = 'dflash2_prefill_q8_jit_fixture_0_v1'
ORDER = prior_fixture.PRIME_ORDER
TAGS = ('QsaOrderedExpQ8JitPack', 'QsaOrderedExpQ8JitSuffix', 'QsaOrderedExpQ8JitAttention')
SCOPE = ('Four independent processes with private empty caches in cold, prepared, prepared, cold order. '
         'Execute the same two exact-bit and guard cases in all four processes. Compare matching '
         'SPIR-V launches and creation intervals, smoke-only clocks and clocks including preparation.')


def key(index):
    return f'dflash2_prefill_q8_jit_fixture_{index}_v2'


def inputs(index):
    native = bank.previous.read(build.ROOT / 'record.json')
    require(closed(native, 'built'), 'complete the pinned direct-Q8 JIT build')
    build.experiment().check(native, historical=True)
    base = probe.basis()
    dossier = probe.pti.committed_json(probe.pti.RESULT, bank.P)
    historical = json.loads(probe.pti.blob(bank.P, FAILED_PROTOCOL, str(probe.pti.RESULT.relative_to(bank.P))))
    failed = dossier[FAILED_KEY]
    failure, = failed['outcomes']
    require(failed == historical[FAILED_KEY] and failed['stage'] == 'failed' and not failed['active']
            and failure['native_exit_code'] == -15 and not failure['fresh_faults'],
            'preserve the failed original Q8 stdout protocol observation')
    collector = prior_fixture.closed_filtered_collector(dossier)
    proof = dossier[prior_fixture.previous.collector.KEY]
    observed, = proof['outcomes']
    retained_runtime, runtime = native['foundation']['runtime_manifest'], base['runtime_manifest']
    require(native['driver'] == base['driver'] == proof['driver']
            and retained_runtime['files'] == runtime['files']
            and bank.sha(retained_runtime['path']) == retained_runtime['sha256'] == runtime['sha256']
            and observed['passed'] and observed['coverage'] == {'cases': 16} and not observed['fresh_faults']
            and proof['tools'] == collector['artifacts'] and proof['metadata_build_sha256'] == bank.signature(collector)
            and all(proof[k] == base[k] for k in ('boot', 'driver', 'level_zero_driver', 'runtime_manifest',
                                                 'native_validation_probe')),
            'require the checked driver, provider and bounded module collector')
    fields = dict(base, fixture=native['binaries'][TARGET],
                  build_sha256=bank.signature(builder.compact(native)), native_source_commit=native['native_source_commit'],
                  tools=collector['artifacts'], metadata_build_sha256=bank.signature(collector),
                  expected_prefix_kernels=list(TAGS), order=list(ORDER), index=index,
                  previous_protocol_failure=bank.signature(failed))
    outcomes = []
    for i in range(index):
        record = probe.validation.committed(probe.pti.RESULT, (key(i),))
        outcome, = record['outcomes']
        require(closed(record, 'closed') and record['index'] == i
                and all(record[name] == fields[name] for name in (
                    'order', 'fixture', 'native_source_commit', 'build_sha256', 'metadata_build_sha256',
                    'runtime_manifest', 'tools', 'boot', 'driver'))
                and outcome['passed'] and not outcome['fresh_faults'], 'commit each ordered paired capture first')
        outcomes.append(outcome)
    return dict(fields, prior_sha256=[bank.signature(outcome) for outcome in outcomes]), outcomes


def summarize(traces):
    pairs = [(traces[0], traces[1]), (traces[3], traces[2])]

    def image_layout(row):
        return {(tuple(module['kernels']), module['bytes'])
                for key in ('modules_before_smoke', 'modules_during_smoke') for module in row[key]}

    same_work = all(cold['launches'] == prepared['launches'] and image_layout(cold) == image_layout(prepared)
                    for cold, prepared in pairs)
    reuse = all(not cold['modules_before_smoke'] and not prepared['modules_during_smoke']
                for cold, prepared in pairs)
    return dict(matched_launches_and_images=same_work, repeatable_reuse=same_work and reuse,
                ratios=[{clock: prepared['clock_ns'][clock] / cold['clock_ns'][clock]
                         for clock in ('smoke', 'runtime_ready_to_complete')} for cold, prepared in pairs],
                model_speed_qualified=False)


def experiment(index):
    ctx = prior_fixture.reference.experiment('suffix')
    ctx.KEY, ctx.THIS = key(index), THIS
    ctx.ROOT = bank.B / ctx.KEY.replace('_', '-')
    ctx.fixture_inputs = lambda: inputs(index)[0]
    ctx.coverage = lambda text: q8.value_samples(text, 'smoke')
    original_command = ctx.command
    census = bank.basis.core.source.device.load_module('q8_jit_launch_census', bank.P / prior_fixture.TRACE_READER)
    prepared = ORDER[index] == 'prepared'
    phase = {}

    def command(row):
        argv, env = original_command(row)
        argv[-1] = '--prepare-q8-jit' if prepared else '--smoke'
        require(env['SYCL_CACHE_PERSISTENT'] == '0' and not {'NEO_CACHE_DIR', 'SYCL_CACHE_DIR'} & env.keys(),
                'use the qualified private JIT cache policy')
        return argv, env

    def before_cases(io):
        now = lambda: time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
        phase['runtime_release'] = now()
        require(io.line(20).startswith('timer calls=10000 '), 'missing Q8 fixture clock calibration')
        if prepared:
            prefix = 'QSA_Q8_JIT_PREPARED kernels=3 seconds='
            line = io.line(45)
            require(line.startswith(prefix), 'missing direct-Q8 JIT preparation marker')
            phase['prepare_s'] = float(line.removeprefix(prefix))
            require(math.isfinite(phase['prepare_s']) and phase['prepare_s'] > 0, 'invalid preparation duration')
        require(io.line(20) == 'QSA_BF16_READY before-q8-smoke', 'missing first smoke launch boundary')
        phase['smoke_release'] = now()
        io.send(b'X')
        for _ in range(2):
            require(io.line(30).startswith('q8_v_checked '), 'missing Q8 scratch checks')
            case = io.line(30)
            require(case.startswith('case cells=97 queries=3 cap=33 page_size=4 ')
                    and case.endswith('full_bits=PASS guards=PASS inputs=PASS status=PASS'),
                    'missing completed Q8 smoke case')
        phase['completed'] = now()
        return phase

    def modules(root, pid, begin, end, errors, expected):
        release, cut, complete = (phase[name] for name in ('runtime_release', 'smoke_release', 'completed'))
        require(begin < release < cut < complete < end and expected == list(TAGS), 'invalid Q8 fixture clocks')
        launches = census.launch_census(errors)['per_kernel'].values()
        selected = {}
        for tag in TAGS:
            entry, = [item for item in launches if item['name'] and tag in item['name']]
            require(entry['launches'] > 0, 'direct Q8 packing or attention did not run')
            selected[entry['name']] = entry['launches']
        result = legacy.modules(root, pid, begin, end, errors, sorted(selected))
        records = probe.module_metadata.read(errors, pid, begin, end)
        before, during = [], []
        for record in records:
            names = sorted({item['name'] for item in record['kernels'] if item['name'] in selected
                            and not item['truncated']})
            if names:
                require(record['format'] == 'spirv' and (record['stop'] <= cut or record['start'] >= cut),
                        'Q8 module format or timing boundary differs')
                group = before if record['stop'] <= cut else during
                group.append(dict(kernels=names, bytes=record['size'], ns=record['stop'] - record['start']))
        require({name for item in before + during for name in item['kernels']} == selected.keys(),
                'missing module creation evidence for a dispatched Q8 kernel')
        result.update(launches=selected, modules_before_smoke=before, modules_during_smoke=during,
                      clock_ns=dict(smoke=complete - cut, runtime_ready_to_complete=complete - release))
        if index == len(ORDER) - 1:
            _, outcomes = inputs(index)
            owners = {(outcome['validation']['pid'], outcome['capture_raw_ns'][0]) for outcome in outcomes}
            require(len(owners | {(pid, begin)}) == len(ORDER), 'require four fresh fixture processes')
            result['decision'] = summarize([outcome['trace'] for outcome in outcomes] + [result])
        return result

    ctx.command, ctx.modules = command, modules
    return ctx, before_cases


if __name__ == '__main__':
    ordinal, action = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON and ordinal in tuple(map(str, range(len(ORDER))))
            and action in ('prepare', 'run'), 'select one pinned Q8 JIT fixture stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        ctx, before_cases = experiment(int(ordinal))
        if action == 'prepare':
            ctx.prepare(scope=SCOPE)
        else:
            require(not any((ctx.ROOT / ctx.ARM / 'cache').iterdir()), 'private Q8 JIT cache is no longer empty')
            ctx.execute(prefixes=(), module_format='spirv', before_cases=before_cases)
