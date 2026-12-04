"""Measure width-four GR replay on the same coherent Arc archives as the parity fixture."""

import fcntl
import json
import math
from pathlib import Path
import shlex
import statistics
import subprocess
import sys

sys.dont_write_bytecode = True
import decode_qsa_score_grid as graph
import dflash2_decode_gr_down_check as parity


bank, basis, require = graph.bank, graph.basis, graph.require
validation, sha = graph.validation, graph.sha
KEY = 'dflash2_decode_gr_down_graph_v1'
ROOT = bank.B / KEY.replace('_', '-')
TARGET = 'decode_gr_down_graph'
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
FIXTURE = 'bench/sycl/decode_gr_down_graph.cpp'
TEMPLATE = 'tests/sycl/fused_gr.cpp'
BASE = '692168b9ce30fd40e69ac9d169078d3e9028918c'
STAGES = ('smoke', '0', '1', '2')
MODES = ('smoke', 'forward', 'reverse', 'forward')
LAYERS, SWEEPS, BATCHES, PROFILE_SWEEPS = 12, 64, 5, 5
PLAN = dict(stages=dict(zip(STAGES, MODES)), width=4, layers=LAYERS, sweeps=SWEEPS, pairs=BATCHES,
            limits=graph.LIMITS, profiling=dict(mode='profile', sweeps=PROFILE_SWEEPS, after='closed'),
            scope='Compare pending-write and injection GR reads, twelve distinct BF16 matrices, shared scratch per arm. '
                  'Check actual 12 or 9 nodes, exact arm outputs and every guarded field at every layer.',
            eligibility='First sweep and graph setup are separate. Record five alternating clean pairs per process, '
                        'three independent processes. Floor 10 ms and wall timer cost at most 1%. '
                        'Need three pair wins and median candidate/stock below one in each process.',
            profile_scope='Sum the twelve disjoint graph envelopes separately from sweep wall time. '
                          'Use ordinary adapter timestamps and leave them off in clean comparisons.')


def inputs(revision):
    c = parity.fixture()
    parent, probe = c.build()
    proof = bank.previous.historic(BASE, parity.KEY)
    receipt = bank.previous.read(parity.ROOT / 'record.json')
    identity = bank.signature(parity.checks.builder.compact(parent))
    require(proof == validation.committed(bank.RESULT, (parity.KEY,))
            == {k: v for k, v in receipt.items() if k != 'environment'}
            and proof['passed'] and proof['complete'] and proof['ownership_closed']
            and not proof['active'] and not proof['results'][0]['fresh_faults']
            and proof['native_source_commit'] == parent['native_source_commit']
            and proof['build_sha256'] == identity, 'require the closed same-build parity case')
    envelope = c.parameters(parent, probe)
    paths = (THIS, FIXTURE, graph.THIS, graph.LINK_DRIVER, parity.THIS, parity.checks.THIS, parity.build.THIS)
    committed = {p: validation.git('show', revision + ':' + p) for p in paths}
    require(all((bank.P / p).read_bytes() == raw for p, raw in committed.items()), 'commit the exact graph fixture inputs')
    overlay = {FIXTURE: committed[FIXTURE]}

    native_dir = parity.build.ROOT / 'build'
    fixture_dir = ROOT / 'fixture-build'
    database = native_dir / 'compile_commands.json'
    units = json.loads(database.read_bytes())
    source = str(parity.build.ROOT / 'source' / TEMPLATE)
    unit, = (u for u in units if u['file'] == source and u['output'].startswith('CMakeFiles/' + parity.build.TARGET + '.dir/'))
    stock_object = unit['output']
    argv = shlex.split(unit['command'])
    require(Path(unit['directory']) == native_dir and argv[-4:] == ['-o', stock_object, '-c', source]
            and all(x in argv for x in ('-fsycl', '-fno-fast-math', '-ffp-contract=off'))
            and not any(x in argv for x in ('-ffast-math', '-Ofast')), 'strict graph compile recipe changed')
    obj = str(fixture_dir / 'gr-graph.o')
    compile_argv = [*argv[:-4], '-MD', '-MF', obj + '.d', '-o', obj, '-c', str(fixture_dir / FIXTURE)]

    ninja = '/usr/bin/ninja'
    require(sha(ninja) == parent['build_tools'][ninja], 'the retained Ninja tool changed')
    raw = subprocess.check_output([ninja, '-t', 'commands', parity.build.TARGET], cwd=native_dir, text=True, timeout=20)
    link = shlex.split(raw.splitlines()[-1])
    libraries = tuple(x for x in link if x.endswith('.a'))
    require(link[:2] == [':', '&&'] and link[-2:] == ['&&', ':'] and '-Wl,-t' in link
            and link.count(stock_object) == 1 and link[link.index('-o') + 1] == parity.build.TARGET
            and link[2] == argv[0] and libraries == graph.LIBRARIES, 'retained graph link recipe changed')
    link = link[2:-2]
    link[link.index('-o') + 1] = str(fixture_dir / TARGET)
    link[link.index(stock_object)] = obj
    commands = [compile_argv, [link[0], '-v', *link[1:]]]
    archives = {str(native_dir / p): parent['actual_inputs']['produced'][str(native_dir / p)] for p in libraries}
    fields = {k: envelope[k] for k in ('boot', 'driver', 'native_source_commit', 'native_validation_probe', 'runtime_manifest')}
    fields.update(native_build_sha256=identity, parity_commit=BASE, source_commit=revision,
                  input_sha256=bank.stage.hashed(committed), overlay_sha256=bank.stage.hashed(overlay),
                  compile_database_sha256=sha(database), parent_environment_sha256=bank.signature(parent['recipe']['environment']),
                  commands=commands, archives=archives, plan=PLAN)
    return fields, parent, overlay


def observations(output, mode):
    lines = output.strip().splitlines()
    require(len(lines) >= 4 and lines[-1] == 'decode GR graph completed', 'graph fixture did not complete')
    reverse = int(mode == 'reverse')
    checked = 1 if mode == 'smoke' else LAYERS
    require(lines[2] == f'checked {checked} exact guarded GR layers', 'incomplete graph output coverage')
    setup = {}
    for arm, line in zip((reverse, reverse ^ 1), lines[:2], strict=True):
        kind, row_arm, recorded, replayed = line.split()
        recorded, replayed = float(recorded), float(replayed)
        require(kind == 'first' and int(row_arm) == arm and all(math.isfinite(ms) and ms > 0 for ms in (recorded, replayed)),
                'invalid first sweep timing or order')
        setup[str(arm)] = dict(recording_ms=recorded, first_sweep_ms=replayed)
    rest = lines[3:-1]
    if mode == 'smoke':
        require(not rest, 'unexpected smoke timing batches')
        return setup, [], []

    profiled = mode == 'profile'
    clock_ms = 0.0
    if not profiled:
        kind, value = rest.pop(0).split()
        clock_ms = float(value)
        require(kind == 'clock' and math.isfinite(clock_ms) and clock_ms > 0, 'invalid wall timer cost')
    ordered = [(b, (b + i + reverse) % 2) for b in range(PROFILE_SWEEPS if profiled else BATCHES) for i in range(2)]
    rows = []
    for (batch, arm), line in zip(ordered, rest, strict=True):
        kind, row_batch, row_arm, *values = line.split()
        require((int(row_batch), int(row_arm)) == (batch, arm), 'invalid graph sample order')
        if profiled:
            ns, ticks, wall = values
            ns, ticks, wall = int(ns), int(ticks), float(wall)
            require(kind == 'device' and ns >= LAYERS * ticks > 0 and math.isfinite(wall) and wall > 0,
                    'invalid aggregate graph timing')
            rows.append(dict(batch=batch, arm=arm, ns=ns, tick_ns=ticks, wall_ms=wall))
        else:
            ms, = map(float, values)
            require(kind == 'sample' and math.isfinite(ms) and ms >= max(10., 100. * clock_ms),
                    'short wall batch or excessive timer overhead')
            rows.append(dict(batch=batch, arm=arm, ms=ms, clock_ms=clock_ms))
    return (setup, [], rows) if profiled else (setup, rows, [])


def decision(processes):
    require(len({(v['native_identity']['pid'], v['native_identity']['start_ticks']) for v in processes}) == len(STAGES),
            'independent graph process identities required')
    pairs = []
    for process in processes[1:]:
        values = {(r['batch'], r['arm']): r['ms'] for r in process['samples']}
        ratios = [values[b, 1] / values[b, 0] for b in range(BATCHES)]
        pairs.append(dict(stage=process['stage'], ratios=ratios, median=statistics.median(ratios),
                          wins=sum(r < 1 for r in ratios)))
    return dict(pairs=pairs, eligible_for_model=all(p['median'] < 1 and p['wins'] >= 3 for p in pairs),
                model_speed_qualified=False)


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', 'build', 'profile', *STAGES),
            'use the pinned interpreter and one planned GR graph stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        ctx = basis.core.source.device.load_module('down_projection_graph_comparison', Path(graph.__file__))
        ctx.KEY, ctx.ROOT, ctx.BUILD, ctx.TARGET = KEY, ROOT, ROOT / 'fixture-build', TARGET
        ctx.PRIMARY, ctx.STAGES, ctx.MODES = parity.build.ROOT, STAGES, MODES
        ctx.inputs, ctx.observations, ctx.decision = inputs, observations, decision
        ctx.main(action)
