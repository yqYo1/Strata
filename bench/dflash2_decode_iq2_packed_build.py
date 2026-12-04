"""Project the measured IQ2_S lookup change onto the coherent DFlash2 build."""

import fcntl
import json
from pathlib import Path
import shlex
import sys

sys.dont_write_bytecode = True
import dflash2_decode_cpu_top5_build as delayed
from official_model_sources import merge_delta, once


bank, recovery, require = delayed.bank, delayed.recovery, delayed.require
builder, legacy, validation = recovery.builder, recovery.legacy, delayed.validation
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_iq2_packed_native_v2'
ROOT = bank.B / KEY.replace('_', '-')
TREE = ROOT / 'source'
COMPONENT = '2ca53de6f1b6fb12803a092c18f848b73f95c786'
COMPONENT_PATH = 'bench/results/2026-10-15-pr6-recovery-audit/cpu-iq2-packed-index-current.json'
CPU_PATCH = '017cbd1e6a02d9bc376b401c486354f094e914b5'
MODEL_PATCH = 'aa795cb808a1acc545368bbe6e31d5e6dffce527'
NATIVE_EXPERT = 'src/kernels/cpu/native_expert.cpp'
CPU_UNITS = (NATIVE_EXPERT, 'src/kernels/cpu/iq2_pair_avx2.cpp')
HOST_SOURCE = 'tests/cpu/iq2_phase.cpp'
CMAKE = 'CMakeLists.txt'
HOST_TARGET = 'sycl_iq2_phase_scope_test'
DEFINE = '-DSTRATA_CPU_IQ2_PACKED_INDEX_FIXTURE=1'
OPTION = '-DSTRATA_CPU_IQ2_PACKED_INDEX:BOOL=ON'

MODES = ('0', '1', 'packed-index')
REFERENCE_MODE = '1'
COMPARISON = dict(
    selector='STRATA_IQ2_PAIR',
    reference=REFERENCE_MODE,
    order=[list(MODES[i:] + MODES[:i]) for i in range(len(MODES))],
    workloads=['regular-code', 'varied-prose'],
    contrasts=[['0', '1'], ['1', 'packed-index'], ['0', 'packed-index']],
    admission='Pass the same-build phase fixture in all three modes. In separate bounded Arc requests, '
              'audit zero paired work with pairing disabled and positive paired NT1 work in both paired settings, '
              'and confirm the same prompt handoff, output, DFlash2 draft work and closed owners.',
    scope='Use nine independent first-long processes per workload with the same exact 96K prompt and '
          'standard warmups. Keep the prefill, resident placement, DFlash2 settings and stock tail policy '
          'fixed. Leave admission observers absent from the clean processes.',
    decision='Compare the two adjacent steps and the end-to-end change within each triplet. Require '
             'matched actual prefill and decode work for exact substitution. For each contrast, require '
             'at least two decode wins, a paired geometric-mean gain, and median prefill and TTFT '
             'time ratios at or below one. Keep the individual results, including failed contrasts.',
    limits='Sustained speed is a separate result from the phase/dispatch checks. Agent sessions, '
           'full-context recovery and wider adoption remain separate gates.',
)
HOST_SUCCESS = ('iq2_phase_scope cases=12 pair={enabled} prefill_pair_rows=0 decode_dispatch=PASS '
                'NT2_reference=PASS bits=PASS guards=PASS scope_restore=PASS\n')


def cmake_projection(original):
    before = validation.git('show', f'{MODEL_PATCH}^:{CMAKE}')
    proposed = validation.git('show', f'{MODEL_PATCH}:{CMAKE}')
    anchors = (
        (b'option(STRATA_NATIVE_EXPERTS "Native (IQ) expert support through ggml-cpu" ON)\n',
         b'option(STRATA_CPU_IQ2_PACKED_INDEX ', b'\nendif()\n'),
        (b'  target_compile_definitions(strata_kernels_cpu PUBLIC STRATA_NATIVE_EXPERTS=1)\n',
         b'  if(STRATA_CPU_IQ2_PACKED_INDEX)\n', b'\n  endif()\n'),
    )
    additions = []
    for anchor, begin, end in anchors:
        start = proposed.index(begin)
        addition = proposed[start:proposed.index(end, start) + len(end)]
        additions.append((anchor, anchor + addition))
    projected, reversed_patch = original, proposed
    for anchor, expanded in additions:
        projected = once(projected, anchor, expanded)
        reversed_patch = once(reversed_patch, expanded, anchor)
    require(reversed_patch == before, 'CMake patch must only add the option and scoped targets')
    recovered = projected
    for anchor, expanded in additions:
        recovered = once(recovered, expanded, anchor)
    require(recovered == original, 'CMake projection must reverse to the measured reference')
    return projected


def inputs(revision):
    proof = json.loads(validation.git('show', f'{COMPONENT}:{COMPONENT_PATH}'))
    require(legacy.retained.closed(proof, 'closed') and proof['passed'] and proof['complete']
            and proof['plan']['source']['revision'] == CPU_PATCH and proof['plan']['packed_index']
            and len(proof['measure_evidence']) == 6
            and proof['eligible_down_formats'] == [20, 42]
            and all(d['performance_gate_passed'] for d in proof['decisions']),
            'require the closed two-format Zen 3 pool comparison')
    measured = bank.previous.read(delayed.DELAYED_ROOT / 'record.json')
    compact = builder.compact(measured)
    require(legacy.retained.closed(measured, 'built')
            and compact == validation.committed(bank.RESULT, (delayed.DELAYED_KEY,)),
            'require the recoverable after-32 reference build')
    fields, payload, native, _ = delayed.delayed_inputs(measured['source_commit'])
    require(all(measured[k] == v for k, v in fields.items())
            and bank.stage.hashed(payload) == measured['source_files'],
            'the reconstructed DFlash2 reference changed')
    overlays = {}
    for patch, paths in (
        (CPU_PATCH, (*CPU_UNITS, 'include/strata/kernels/cpu/iq2_pair_avx2.hpp')),
        (MODEL_PATCH, (HOST_SOURCE,)),
    ):
        for path in paths:
            original = payload[path]
            updated = merge_delta(original, path, patch + '^', patch)
            require(updated != original and merge_delta(updated, path, patch, patch + '^') == original,
                    'the isolated source projection must reverse: ' + path)
            if path == NATIVE_EXPERT:
                # The component base already included <cstring>. The measured
                # model base needs it explicitly for the projected selector.
                anchor = b'#include <cstdlib>\n'
                include = b'#include <cstring>\n'
                require(include not in updated, 'the model-base headers changed')
                updated = once(updated, anchor, anchor + include)
            overlays[path] = updated
    overlays[CMAKE] = cmake_projection(payload[CMAKE])
    source_files = bank.stage.hashed(payload | overlays)
    require({p for p in source_files if source_files[p] != measured['source_files'][p]} == set(overlays),
            'a source outside the announced projection changed')
    old, new = str(delayed.DELAYED_ROOT), str(ROOT)
    recipe = measured['recipe']
    configure = [arg.replace(old, new) for arg in recipe['configure']] + [OPTION]
    require(configure[2:5] == [str(TREE), '-B', str(ROOT / 'build')]
            and '-DSTRATA_CPU_ARCH:STRING=znver3' in configure and HOST_TARGET not in recipe['targets'],
            'retain the exact Linux SYCL Zen 3 build recipe')
    current_controller = (bank.P / THIS).read_bytes()
    require(current_controller == validation.git('show', f'{revision}:{THIS}'),
            'commit the exact packed-index build controller')
    controls = fields['controller_sources'] | {THIS: bank.sha(bank.P / THIS)}
    fields.update(source_commit=revision, native_source_commit=MODEL_PATCH,
        native_base_commit=measured['native_source_commit'], base_binary=measured['binaries']['strata'],
        base_build_sha256=bank.signature(compact), source_files=source_files, controller_sources=controls,
        decode_comparison=COMPARISON,
        projection=dict(measured['projection'], iq2_packed_overlays=bank.stage.hashed(overlays),
                        iq2_component_record=COMPONENT, iq2_component_sha256=bank.signature(proof)),
        recipe=dict(configure=configure, targets=[*recipe['targets'], HOST_TARGET],
                    environment={k: v.replace(old, new) for k, v in recipe['environment'].items()}))
    return fields, payload | overlays, native, measured


def check(row, committed=True):
    if committed:
        require(builder.compact(row) == validation.committed(bank.RESULT, (KEY,)),
                'commit the preceding packed-index build stage')
    fields, _, native, base = inputs(row['source_commit'])
    require(all(row[k] == v for k, v in fields.items()) and row['driver'] == builder.guards.driver_guard()
            and {p.relative_to(TREE).as_posix() for p in TREE.rglob('*') if p.is_file()} == fields['source_files'].keys()
            and all(bank.sha(TREE / p) == h for p, h in fields['source_files'].items())
            and all(bank.sha(p) == h for p, h in row.get('configured_files', {}).items()),
            'packed-index source, configuration or driver changed')
    if row['stage'] in ('configured', 'built'):
        commands = bank.previous.read(ROOT / 'build' / 'compile_commands.json')
        selected = {str(TREE / path) for path in (*CPU_UNITS, HOST_SOURCE)}
        variant_commands = [c for c in commands if DEFINE in shlex.split(c['command'])]
        require({c['file'] for c in variant_commands} == selected and len(variant_commands) == len(selected)
                and all('-march=znver3' in shlex.split(c['command'])
                        for c in variant_commands if c['file'] != str(TREE / HOST_SOURCE)),
                'the packed-index macro must only reach the measured CPU units and the phase fixture')
    if row['stage'] == 'built':
        actual = row['actual_inputs']
        require(not actual['partial_archive_reuse'] and actual['uncovered'] == 0
                and actual['fresh_objects'] == base['actual_inputs']['fresh_objects'] + 1
                and all(actual['compiled'].get(str(TREE / p)) == fields['source_files'][p]
                        for p in (*CPU_UNITS, HOST_SOURCE))
                and all(bank.sha(p) == h for group in bank.previous.ACTUAL for p, h in actual[group].items())
                and set(row['binaries']) == set(fields['recipe']['targets'])
                and all(Path(b['path']).stat().st_size == b['bytes'] and bank.sha(b['path']) == b['sha256']
                        for b in row['binaries'].values()), 'require a coherent rebuild and matching binaries')
    return native


def host():
    row = bank.previous.read(ROOT / 'record.json')
    require(legacy.retained.closed(row, 'built') and 'iq2_phase_host' not in row, 'require one host check')
    check(row)
    binary = row['binaries'][HOST_TARGET]
    owner = builder.ownership.Owner(ROOT / 'host',
        lambda: bank.stage.write(ROOT / 'host_ownership.json', owner.commands))
    result = dict(passed=False, binary=binary, cases=[])
    try:
        for mode in MODES:
            env = dict(row['recipe']['environment'], STRATA_IQ2_PAIR=mode, STRATA_IQ2_PAIR_AUDIT='1',
                       STRATA_IQ_SINGLE_EXACT='0', STRATA_IQ_MT_MIN='2')
            entry, out, err = owner.run(mode, [binary['path'], '--pair=' + mode], env, TREE,
                wall=30, cpu=30, rss_cap=1 << 30, text_cap=256 << 10, file_cap=1 << 20, total_cap=2 << 20)
            expected = ('iq2_phase_scope packed_index=PASS\n' if mode == 'packed-index' else '') + \
                HOST_SUCCESS.format(enabled=int(mode != '0'))
            require(builder.ownership.closed(entry) and entry['exit_code'] == 0 and not err.read_bytes()
                    and out.read_text() == expected and bank.sha(binary['path']) == binary['sha256'],
                    'phase or exact arithmetic check failed: ' + mode)
            result['cases'].append(mode)
        result['passed'] = True
    except BaseException as error:
        result['error'] = str(error)
        raise
    finally:
        row['iq2_phase_host'] = result
        row['commands'] += owner.commands
        row['active'] = owner.active is not None
        row['ownership_closed'] = not row['active'] and all(builder.ownership.closed(x) for x in row['commands'])
        legacy.save(row)


def main(action):
    require(sys.executable == bank.basis.reference.model.PYTHON, 'use the pinned Python')
    if action == 'source-check':
        revision = validation.git('rev-parse', 'HEAD').decode().strip()
        fields, _, _, _ = inputs(revision)
        print(json.dumps(dict(source_files=len(fields['source_files']),
            overlays=fields['projection']['iq2_packed_overlays'], configure_flag=OPTION,
            targets=len(fields['recipe']['targets']), order=COMPARISON['order']), sort_keys=True))
        return
    require(action in ('prepare', 'configure', 'compile', 'host'), 'select one build stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        legacy.KEY, legacy.ROOT, legacy.TREE, legacy.inputs, legacy.check = KEY, ROOT, TREE, inputs, check
        builder.KEY, builder.ROOT, builder.check, builder.save = KEY, ROOT, check, legacy.save
        if action == 'prepare':
            require(not (delayed.DELAYED_ROOT / 'build').exists(),
                    'release the concluded after-32 candidate generation before projecting its successor')
            legacy.prepare(scope='Same DFlash2 prefill and placement, with unpaired, paired and packed-index CPU decode modes.',
                           retention='Keep both measured phase references and this candidate through its isolated comparisons.')
        elif action == 'host':
            host()
        else:
            row = bank.previous.read(ROOT / 'record.json')
            builder.TARGETS = row['recipe']['targets']
            builder.execute(action)


if __name__ == '__main__':
    main(*sys.argv[1:])
