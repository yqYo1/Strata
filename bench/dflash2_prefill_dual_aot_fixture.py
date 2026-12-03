"""Check each ordered-exp image from the same Arc prefill build."""

import fcntl
import hashlib
import json
import math
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
import dflash2_prefill_dual_aot_build as build
import dflash2_prefill_two_pass_aot_fixture as previous


bank, builder, require = build.bank, build.builder, build.require
legacy, probe, reference = previous.legacy, previous.probe, previous.reference
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
TRACE_READER = 'tools/sycl/kernel_trace.py'
SELECTOR = 'STRATA_SYCL_PREFILL_QSA_AOT'
PRIME_ORDER = ('cold', 'prepared', 'prepared', 'cold')
PRIME_TAGS = ('QsaOrderedExpJitPack', 'QsaOrderedExpJitSuffix', 'QsaOrderedExpJitAttention')
FILTERED_COLLECTOR_QUALIFICATION = 'bf0c9e457f9aa6345ac00c0338d67b7b0b036f9e'


def key(image, case):
    return f'dflash2_prefill_dual_aot_{image}_{case}_v1'


def fixture_inputs(image, case):
    native = bank.previous.read(build.ROOT / 'record.json')
    require(build.legacy.retained.closed(native, 'built'), 'build both prefix images first')
    build.context().check(native)
    base = previous.collector.baseline(metadata=True)
    attribution = native['projection']['attribution']
    measured = probe.validation.committed(bank.RESULT, (attribution['key'],))
    require(bank.signature(measured) == attribution['sha256']
            and base['build_sha256'] == native['base_build_sha256']
            and base['driver'] == native['driver'] == measured['driver']
            and base['tools'] == measured['collector_proof']['tools']
            and all(base[k] == measured[k] for k in ('boot', 'runtime_manifest', 'native_validation_probe')),
            'require the measured reference, runtime and module collector')
    expected = reference.EXPECTED if case == 'smoke' else reference.EXPECTED_SUFFIX
    fields = dict(base, fixture=native['binaries'][legacy.TARGET], selected_image=image, fixture_case=case,
                  reference_build_sha256=native['base_build_sha256'], build_sha256=bank.signature(builder.compact(native)),
                  native_source_commit=native['native_source_commit'], expected_prefix_kernels=list(expected))
    if case == 'suffix':
        smoke = probe.validation.committed(probe.pti.RESULT, (key(image, 'smoke'),))
        outcome, = smoke['outcomes']
        require(build.legacy.retained.closed(smoke, 'closed')
                and all(fields[k] == smoke[k] for k in ('fixture', 'build_sha256', 'selected_image', 'tools', 'boot', 'driver'))
                and outcome['coverage']['exact_FP32_state'] and not outcome['fresh_faults'],
                'pass the exact-state check on this image before checking the retained-page path')
        fields['smoke_evidence_sha256'] = bank.signature(smoke)
    return fields


def experiment(image, case):
    ctx = reference.experiment(case)
    ctx.KEY, ctx.THIS = key(image, case), THIS
    ctx.ROOT = bank.B / ctx.KEY.replace('_', '-')
    ctx.fixture_inputs = lambda: fixture_inputs(image, case)
    command = ctx.command
    census = bank.basis.core.source.device.load_module('dual_prefix_kernel_trace', bank.P / TRACE_READER)

    def launch(row):
        argv, env = command(row)
        require(SELECTOR not in env, 'unexpected inherited prefill image selection')
        env[SELECTOR] = str(int(image == 'aot'))
        return argv, env

    def modules(root, pid, begin, end, errors, expected):
        launched = census.launch_census(errors)['per_kernel'].values()
        prefix = {entry['name']: entry['launches'] for entry in launched if entry['name']
                  and 'prefix_batch_impl' in entry['name']}
        aot = {name for name in prefix if 'prefill_aot_image' in name}
        jit = {name for name in prefix if hashlib.sha256(name.encode('ascii')).hexdigest() in expected}
        selected, other = (aot, jit) if image == 'aot' else (jit, aot)
        require(len(selected) == len(expected) and not other, 'the actual full-prefix or suffix launches use another image')
        result = legacy.modules(root, pid, begin, end, errors, sorted(prefix))
        formats = result['formats']
        require(all(origin == ['native' if name in aot else 'spirv'] for name, origin in formats.items()),
                'the chosen packed-prefix kernels or independent probes use another module format')
        return dict(result, formats={name: formats[name] for name in sorted(selected)}, selected_image=image,
                    selected_launches={name: prefix[name] for name in sorted(selected)},
                    independent_prefix_kernels=len(prefix) - len(selected))

    ctx.command, ctx.modules = launch, modules
    return ctx


def prime_key(index):
    return f'dflash2_prefill_qsa_jit_prime_{index}_v1'


def closed_filtered_collector(dossier):
    collector = previous.collector.collector
    historical = json.loads(probe.pti.blob(bank.P, FILTERED_COLLECTOR_QUALIFICATION,
                                          str(probe.pti.RESULT.relative_to(bank.P))))
    row = dossier[collector.KEY]
    require(row == historical[collector.KEY] == bank.previous.read(collector.ROOT / 'record.json')
            and dossier[previous.collector.KEY] == historical[previous.collector.KEY]
            and row['stage'] == 'built' and row['passed'] and row['ownership_closed'] and not row['active'],
            'require the original closed four-API collector build and fixture')
    plan = row['plan']
    pins = plan['source_inputs']
    sources = dict(bank.stage.source.blobs(bank.P, plan['source_commit'], pins))
    origin = collector.metadata.ROOT
    original = dossier[collector.metadata.KEY]
    source_trace = (origin / 'tracing.gen').read_bytes()
    require(bank.stage.hashed(sources) == pins
            and plan['api_callbacks'] == list(collector.APIS)
            and original == bank.previous.read(origin / 'record.json')
            and original['stage'] == 'built' and original['passed'] and original['ownership_closed']
            and not original['active']
            and plan['original_collector'] == probe.pti.verify_tools(dossier)
            and bank.sha(origin / 'tracing.gen') == original['plan']['generated']['tracing.gen']
            and bank.sha(origin / 'libunitrace_tool.so') == plan['reference_collector_sha256']
            and all(bank.sha(collector.ROOT / name) == h for name, h in plan['generated'].items())
            and (collector.ROOT / 'tracing.gen').read_bytes() == collector.module_only(source_trace)
            and all(Path(item['path']).stat().st_size == item['bytes'] and bank.sha(item['path']) == item['sha256']
                    for item in row['artifacts'].values()),
            'the historical collector inputs, generated callback source or executables changed')
    return row


def prime_fixture_inputs(index):
    native = bank.previous.read(build.PRIME_ROOT / 'record.json')
    require(build.legacy.retained.closed(native, 'built'), 'build the coherent JIT-preparation fixture first')
    build.prime_check(native)
    base = probe.basis()
    dossier = probe.pti.committed_json(probe.pti.RESULT, bank.P)
    tools = closed_filtered_collector(dossier)
    proof = dossier[previous.collector.KEY]
    reference_outcome, = proof['outcomes']
    require(build.legacy.retained.closed(proof, 'closed') and reference_outcome['coverage'] == {'cases': 16}
            and reference_outcome['passed'] and not reference_outcome['fresh_faults']
            and proof['tools'] == tools['artifacts'] and proof['metadata_build_sha256'] == bank.signature(tools)
            and all(proof[k] == base[k] for k in ('boot', 'driver', 'level_zero_driver', 'runtime_manifest',
                                                 'native_validation_probe')),
            'recover the closed filtered collector fixture without reopening its historical engine')
    build_runtime = native['foundation']['runtime_manifest']
    fixture_runtime = base['runtime_manifest']
    require(native['driver'] == base['driver'] and build_runtime['files'] == fixture_runtime['files']
            and bank.sha(build_runtime['path']) == build_runtime['sha256'] == fixture_runtime['sha256']
            == bank.sha(fixture_runtime['path']),
            'require the original Arc validation and module collector runtime')
    result = dict(base, fixture=native['binaries'][legacy.TARGET], fixture_case='suffix',
                  build_sha256=bank.signature(builder.compact(native)), native_source_commit=native['native_source_commit'],
                  expected_prefix_kernels=list(PRIME_TAGS), prime_index=index, prime_order=list(PRIME_ORDER),
                  tools=tools['artifacts'], metadata_build_sha256=bank.signature(tools),
                  collector_fixture_sha256=bank.signature(proof))
    outcomes = []
    for prior_index in range(index):
        prior = probe.validation.committed(probe.pti.RESULT, (prime_key(prior_index),))
        require(build.legacy.retained.closed(prior, 'closed') and prior['prime_index'] == prior_index
                and all(prior[k] == result[k] for k in ('fixture', 'build_sha256', 'tools', 'boot', 'driver', 'prime_order')),
                'use the exact source, device and ordered preceding trials')
        outcome, = prior['outcomes']
        require(outcome['passed'] and not outcome['fresh_faults'], 'preceding JIT preparation trial failed')
        outcomes.append(outcome)
    result['prior_sha256'] = [bank.signature(outcome) for outcome in outcomes]
    return result, outcomes


def prime_experiment(index):
    ctx = reference.experiment('suffix')
    ctx.KEY, ctx.THIS = prime_key(index), THIS
    ctx.ROOT = bank.B / ctx.KEY.replace('_', '-')
    ctx.fixture_inputs = lambda: prime_fixture_inputs(index)[0]
    command = ctx.command
    census = bank.basis.core.source.device.load_module('jit_prime_launch_census', bank.P / TRACE_READER)
    phase = {}
    prepared = PRIME_ORDER[index] == 'prepared'

    def launch(row):
        argv, env = command(row)
        require(SELECTOR not in env, 'unexpected inherited prefill image selection')
        env[SELECTOR] = '0'
        argv[-1] = '--prepare-jit-prefix' if prepared else '--packed-suffix'
        return argv, env

    def observe_suffix(io):
        phase['runtime_release_raw_ns'] = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
        if prepared:
            prefix = 'QSA_JIT_PREPARED kernels=3 seconds='
            marker = io.line(30)
            require(marker.startswith(prefix), 'missing exact executable bundle preparation marker')
            duration = float(marker.removeprefix(prefix))
            require(math.isfinite(duration) and duration > 0, 'invalid JIT preparation duration')
            phase['prepare_s'] = duration
        require(io.line(20) == 'QSA_BF16_READY before-suffix', 'missing first-launch boundary')
        # The child cannot submit the first fixture kernel before this reply.
        phase['before_suffix_raw_ns'] = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
        io.send(b'X')
        require(io.line(30) == reference.SUFFIX_LINE, 'missing packed suffix result')
        phase['suffix_result_raw_ns'] = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
        return phase

    def modules(root, pid, begin, end, errors, expected):
        release = phase['runtime_release_raw_ns']
        cut = phase['before_suffix_raw_ns']
        complete = phase['suffix_result_raw_ns']
        require(begin < release < cut < complete < end and expected == list(PRIME_TAGS),
                'invalid staged JIT experiment interval')
        launches = census.launch_census(errors)['per_kernel'].values()
        selected = {}
        for tag in expected:
            launch_record, = [entry for entry in launches if entry['name'] and tag in entry['name']]
            selected[launch_record['name']] = launch_record['launches']
        require(len(selected) == len(expected) and min(selected.values()) > 0,
                'fixture must execute all three named ordered-exp JIT kernels')
        result = legacy.modules(root, pid, begin, end, errors, sorted(selected))
        records = probe.module_metadata.read(errors, pid, begin, end)
        wanted = set(selected)
        before, after = [], []
        for record in records:
            names = sorted(k['name'] for k in record['kernels'] if k['name'] in wanted and not k['truncated'])
            if not names:
                continue
            require(record['format'] == 'spirv' and (record['stop'] <= cut or record['start'] >= cut),
                    'unexpected native module or unordered QSA create interval')
            group = before if record['stop'] <= cut else after
            group.append(dict(names=names, image_bytes=record['size'], time_ns=record['stop'] - record['start']))
        seen = {name for item in before + after for name in item['names']}
        require(seen == wanted, 'each launched ordered-exp kernel requires module provenance')
        result.update(arm=PRIME_ORDER[index], launches=selected, before_suffix=before, during_suffix=after,
                      fixture_clock_ns=dict(suffix=complete - cut, runtime_release_to_suffix=complete - release),
                      control_position=not before and bool(after), preparation_reused=bool(before) and not after)
        if index == len(PRIME_ORDER) - 1:
            _, prior = prime_fixture_inputs(index)
            traces = [p['trace'] for p in prior] + [result]
            identities = {(p['validation']['pid'], p['capture_raw_ns'][0]) for p in prior} | {(pid, begin)}
            matched = all(trace['launches'] == selected for trace in traces)
            require(len(identities) == len(traces) and matched, 'require four fresh processes and matching actual JIT work')
            pairs = [(traces[0], traces[1]), (traces[3], traces[2])]
            def images(trace):
                return sorted({(tuple(sorted(set(m['names']))), m['image_bytes'])
                               for m in trace['before_suffix'] + trace['during_suffix']})

            same_images = all(images(a) == images(b) for a, b in pairs)
            clock_ratios = [{clock: b['fixture_clock_ns'][clock] / a['fixture_clock_ns'][clock]
                             for clock in ('suffix', 'runtime_release_to_suffix')} for a, b in pairs]
            result['decision'] = dict(matched_launches=matched, matched_module_layouts=same_images,
                repeatable_reuse=same_images and all(a['control_position'] and b['preparation_reused'] for a, b in pairs),
                prepared_over_cold_fixture_clock_ratios=clock_ratios, model_speed_qualified=False)
        return result

    ctx.command, ctx.modules = launch, modules
    return ctx, observe_suffix


if __name__ == '__main__':
    image, case, action = sys.argv[1:]
    prime = image == '--jit-prime'
    allowed = tuple(map(str, range(len(PRIME_ORDER)))) if prime else ('smoke', 'suffix')
    require(sys.executable == bank.basis.reference.model.PYTHON and image in ('jit', 'aot', '--jit-prime')
            and case in allowed and action in ('prepare', 'run'), 'select one paired Arc fixture stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        if prime:
            ctx, observe_suffix = prime_experiment(int(case))
            if action == 'prepare':
                ctx.prepare(scope='Use a private fresh cache and the same JIT packed suffix in all four processes. '
                                  'Compare module creation before and after the first-use gate in cold, prepared, '
                                  'prepared, cold order. Record the suffix and preparation-inclusive fixture clocks '
                                  'under the same trace. A failed reuse signal does not alter the remaining order.')
            else:
                ctx.execute(prefixes=(), module_format='spirv', before_cases=observe_suffix)
            sys.exit(0)
        ctx = experiment(image, case)
        if action == 'prepare':
            ctx.prepare(scope=f'Bounded {case} on {image} in the dual-image prefill fixture. '
                              'Join successful UR launches with Level Zero module identities.')
        else:
            prefixes = legacy.SMOKE_PREFIXES if case == 'smoke' else (reference.SUFFIX_LINE,)
            ctx.execute(prefixes=prefixes, module_format='native' if image == 'aot' else 'spirv')
