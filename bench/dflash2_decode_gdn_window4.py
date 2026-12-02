"""Compare the two read-only width-four GDN schedules on the measured Arc runtime."""

import fcntl
import json
import math
from pathlib import Path
import shlex
import statistics
import subprocess
import sys

sys.dont_write_bytecode = True
import decode_qsa_score_grid as component
import dflash2_decode_width_graphs as graphs
import official_model_sources


bank, basis, require = graphs.bank, graphs.basis, graphs.require
validation, sha = basis.validation, bank.sha
PARENT = graphs.widths.build.ROOT
KEY = 'dflash2_decode_gdn_window4_v1'
ROOT = bank.B / KEY.replace('_', '-')
BUILD = ROOT / 'fixture-build'
TARGET = 'sycl_gdn_columns_bench'
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
HARNESS = Path(component.__file__).resolve().relative_to(bank.P).as_posix()
MERGE_HELPER = Path(official_model_sources.__file__).resolve().relative_to(bank.P).as_posix()
FIXTURE = 'bench/sycl/gdn_columns.cpp'
KERNEL = 'src/kernels/sycl/fused_gdn.cpp'
HEADER = 'include/strata/kernels/fused_gdn.hpp'
PREIMAGE = '606782a68'
CANDIDATE = '73aeb06c2dbbb84df9de1c046e8c41d69637c7ad'
FIXTURE_PATCH = '32a30f9c6d916c2a5cd9bd5b8ff5e9f5f54245a6'
PROJECTED_FIXTURE_SHA256 = '50dbcf400e35db6ace4d038c387e4ae6bd8d3325dd044b1f907ef75d90d3db22'
STAGES = ('smoke', '0', '1', '2')
ARGS = {stage: ['--decode-window4-bench', stage] for stage in STAGES[1:]}
ARGS['smoke'] = ['--decode-window4-smoke']
LIMITS = dict(component.LIMITS, wall=540, cpu=650)
SMOKE_LIMITS = dict(component.LIMITS, wall=60, cpu=90)
LAYERS, REPEATS, PAIRS = 36, 128, 5
PLAN = dict(stages=list(STAGES), arguments=ARGS, layers=LAYERS, sweeps=REPEATS, pairs=PAIRS,
            budget=LIMITS, smoke_budget=SMOKE_LIMITS,
            scope='Use the exact width-four reference and the independent column schedule on the same ordered '
                  'queue. Keep FP32 input/output and a read-only state. Compare direct dispatch with 36 distinct '
                  'state slices at the verifier stride, with convolution-history guards and reused output scratch.',
            gates='Require the traced four-row smoke with bitwise output, unchanged state and guards, and four '
                  'pre-dispatch refusals. Check all layer outputs and state outside each process timing. '
                  'In each independent clean process use one warm pair and five timed '
                  'pairs, reversing within-process order and the first arm across processes. Require a 100 ms '
                  'batch floor, 100 timer ticks and an empty marker gap at most 1% of each device interval.',
            decision='Require a lower paired median wall-time ratio and at least three wall-time wins in each '
                     'process. Record both clocks. A pass allows a separate native graph comparison.',
            stop='Stop on the first invalid timing, numerical, runtime, ownership or Xe result. Preserve samples.')


def inputs(revision):
    graph = graphs.experiment(4)
    evidence = validation.committed(bank.RESULT, (graph.KEY,))
    live = graph.baseline()
    require(evidence['complete'] and evidence['passed'] and evidence['ownership_closed']
            and evidence['decision']['attribution_eligible']
            and all(evidence[k] == live[k] for k in ('binary', 'native_build_sha256')), 'require the closed width-four bracket')
    parent = bank.previous.read(PARENT / 'record.json')
    pins = graph.pins(revision)
    for name in (THIS, HARNESS, component.LINK_DRIVER, MERGE_HELPER):
        committed = validation.git('show', revision + ':' + name)
        require(committed == (bank.P / name).read_bytes(), 'commit the exact controller input: ' + name)
        pins[name] = sha(bank.P / name)

    overlay = {}
    for name in (FIXTURE, KERNEL, HEADER):
        stock = PARENT / 'source' / name
        require(stock.read_bytes() == validation.git('show', PREIMAGE + ':' + name)
                and sha(stock) == parent['source_files'][name], 'the retained GDN preimage differs: ' + name)
        overlay[name] = validation.git('show', CANDIDATE + ':' + name)
    original = overlay[FIXTURE]
    merge = official_model_sources.merge_delta
    overlay[FIXTURE] = merge(original, FIXTURE, FIXTURE_PATCH + '^', FIXTURE_PATCH)
    require(bank.stage.hashed({FIXTURE: overlay[FIXTURE]})[FIXTURE] == PROJECTED_FIXTURE_SHA256
            and merge(overlay[FIXTURE], FIXTURE, FIXTURE_PATCH, FIXTURE_PATCH + '^') == original,
            'the fixture change must project and reverse against the original width-four source')

    parent_build = PARENT / 'build'
    database = parent_build / 'compile_commands.json'
    units = json.loads(database.read_bytes())
    commands, objects = [], {}
    for name in (FIXTURE, KERNEL):
        path = str(PARENT / 'source' / name)
        unit, = [u for u in units if u['file'] == path and u['output'].startswith(f'CMakeFiles/{TARGET}.dir/')]
        argv = shlex.split(unit['command'])
        require(Path(unit['directory']) == parent_build and argv[-4:] == ['-o', unit['output'], '-c', path]
                and all(f in argv for f in ('-fsycl', '-fno-fast-math', '-ffp-contract=off'))
                and not any(f in argv for f in ('-ffast-math', '-Ofast')), 'require the retained strict compile recipe')
        obj = str(BUILD / (Path(name).stem + '.o'))
        objects[unit['output']] = obj
        commands.append([argv[0], '-I' + str(BUILD / 'include'), *argv[1:-4], '-MD', '-MF', obj + '.d',
                         '-o', obj, '-c', str(BUILD / name)])

    ninja = '/usr/bin/ninja'
    require(sha(ninja) == parent['build_tools'][ninja], 'the retained Ninja tool changed')
    output = subprocess.check_output([ninja, '-t', 'commands', TARGET], cwd=parent_build, text=True, timeout=20)
    link = shlex.split(output.splitlines()[-1])
    archive, = [word for word in link if word.endswith('.a')]
    require(link[:2] == [':', '&&'] and link[-2:] == ['&&', ':'] and '-Wl,-t' in link
            and link[2] == commands[0][0] and link[link.index('-o') + 1] == TARGET
            and all(link.count(obj) == 1 for obj in objects) and archive == 'libstrata_sycl_runtime.a',
            'the retained GDN fixture link recipe changed')
    objects[TARGET] = str(BUILD / TARGET)
    commands.append([link[2], '-v', *(objects.get(word, word) for word in link[3:-2])])
    library = str(parent_build / archive)
    fields = {k: live[k] for k in ('boot', 'driver', 'native_source_commit', 'native_build_sha256',
                                    'native_validation_probe', 'runtime_manifest')}
    fields.update(source_commit=revision, candidate_commit=CANDIDATE, fixture_patch_commit=FIXTURE_PATCH,
                  controller_sha256=bank.signature(pins),
                  graph_evidence_sha256=bank.signature(evidence), overlay_sha256=bank.stage.hashed(overlay),
                  compile_database_sha256=sha(database), commands=commands, plan=PLAN,
                  parent_environment_sha256=bank.signature(parent['recipe']['environment']),
                  archives={library: parent['actual_inputs']['produced'][library]})
    return fields, parent, overlay


def observations(text, stage):
    lines = text.strip().splitlines()
    require(lines and lines[-1] == 'fixture_status=PASS', 'missing closed GDN fixture')
    rows = [json.loads(line) for line in lines[:-1]]
    smoke = stage == 'smoke'
    expected = dict(kind='decode_window4_smoke' if smoke else 'decode_window4_validation',
                    state_read_only=True, bitwise_output=True, guards=True, status='PASS')
    if smoke:
        require(rows == [dict(expected, rejected=4)], 'missing bounded GDN smoke checks')
        return dict(rejected=4), [], []

    require(len(rows) == 4 + 2 * (PAIRS + 1) + 1 and rows[-1] == dict(expected, state_slices=LAYERS),
            'missing GDN clocks or per-layer correctness')
    process = int(stage)
    controls, samples = rows[:4], rows[4:-1]
    tick_ns = controls[0]['resolution_ns']
    require(type(tick_ns) is int and tick_ns > 0 and all(
        r['kind'] == 'timer_control' and r['process'] == process and r['resolution_ns'] == tick_ns
        and type(r['empty_marker_gap_ns']) is int and r['empty_marker_gap_ns'] >= 0 for r in controls),
        'invalid GDN clock controls')
    empty_ns = max(r['empty_marker_gap_ns'] for r in controls)
    for i, sample in enumerate(samples):
        round_index, slot = divmod(i, 2)
        arm = ('fused', 'columns4')[(process + round_index + slot) % 2]
        require(tuple(sample[k] for k in ('kind', 'process', 'round', 'schedule', 'verifier_layers', 'repetitions'))
                == ('decode_window4_sample', process, round_index - 1, arm, LAYERS, REPEATS), 'timing order or geometry differs')
        queue_ms, wall_ms = (sample[k] for k in ('queue_interval_ms', 'wall_ms'))
        require(math.isfinite(queue_ms) and math.isfinite(wall_ms) and wall_ms > 0 and queue_ms >= 100
                and queue_ms * 1e6 >= 100 * max(empty_ns, tick_ns), 'invalid or ineligible GDN timing sample')
    return dict(resolution_ns=tick_ns, empty_marker_gaps_ns=[r['empty_marker_gap_ns'] for r in controls]), samples, []


def decision(processes):
    identities = {(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}
    require(len(identities) == len(STAGES), 'require distinct native GDN process identities')
    comparisons = []
    for process in processes[1:]:
        pairs = [dict((s['schedule'], s) for s in process['samples'] if s['round'] == i) for i in range(PAIRS)]
        wall, queue = ([p['columns4'][clock] / p['fused'][clock] for p in pairs]
                       for clock in ('wall_ms', 'queue_interval_ms'))
        comparisons.append(dict(stage=process['stage'], wall_median_ratio=statistics.median(wall),
                                wall_wins=sum(r < 1 for r in wall), queue_median_ratio=statistics.median(queue)))
    return dict(processes=comparisons, eligible_for_graph_test=all(
        p['wall_median_ratio'] < 1 and p['wall_wins'] >= 3 for p in comparisons), model_speed_qualified=False)


def experiment():
    ctx = basis.core.source.device.load_module('gdn_window4_controller', component.__file__)
    ctx.KEY, ctx.ROOT, ctx.BUILD, ctx.TARGET, ctx.PRIMARY = KEY, ROOT, BUILD, TARGET, PARENT
    ctx.STAGES = ctx.MODES = STAGES
    ctx.inputs, ctx.observations, ctx.decision = inputs, observations, decision
    device_case = ctx.device_case

    def run(row, parent, stage, mode):
        return device_case(row, parent, stage, mode, arguments=ARGS[stage],
                           limits=SMOKE_LIMITS if stage.endswith('smoke') else LIMITS)

    ctx.device_case = run
    return ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', 'build', *STAGES),
            'use the pinned interpreter and one planned GDN stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        experiment().main(action)
