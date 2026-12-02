"""Check matched GDN state commits and the first dependent reader on Arc."""

import fcntl
import json
import math
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True
import dflash2_decode_gdn_window4 as window4


bank, basis, require, validation = window4.bank, window4.basis, window4.require, window4.validation
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_gdn_commit_v2'
ROOT = bank.B / KEY.replace('_', '-')
SOURCE = 'e14711e0914f6a4a90ece973e42ddeb96e0063d8'
FIXTURE_PATCH = 'ee0dc0956d386b458964367ff50ed838a73e32a7'
FIXTURE_SHA256 = 'fd6f09c390f523dee92e36caa6c0618731ddd4e347757b5d8b0e3c6d5afc3fcc'
STAGES = ('smoke', 'graph-smoke', '0', '1', '2')
ARGS = {stage: ['--decode-commit-graph', stage] for stage in STAGES[2:]}
ARGS.update({'smoke': ['--decode-commit-smoke'], 'graph-smoke': ['--decode-commit-graph-smoke']})
ACCEPTED, ENDPOINTS = (1, 2, 4), ('commit', 'reader')
LAYERS, REPLAYS, ROUNDS = 36, 256, 5
PLAN = dict(stages=list(STAGES), arguments=ARGS, accepted=list(ACCEPTED), endpoints=list(ENDPOINTS),
            layers=LAYERS, replays=REPLAYS, rounds=ROUNDS, budget=window4.LIMITS, smoke_budget=window4.SMOKE_LIMITS,
            scope='Replay one fixed graph per arm over 36 disjoint GDN state slices. Load the identical '
                  'accepted prefix through the ordered queue before each cell.',
            gates='Trace the direct and two-layer graph smoke cases before timing. Match full FP32 state, '
                  'guard buffers and the first ordered reader. Change the accepted length between pairs of '
                  'cases and confirm it against a direct reference. Give each cell one warm pair and five '
                  'alternating timing pairs. Require 100 ms and at least 100 times the empty wall clock.',
            decision='For each accepted length, require at least three of five wall-time wins and a lower '
                     'paired median in every process at both endpoints. Limits apply to the isolated graph. '
                     'Model commit exposure, overlap with drafting, and model adoption need separate evidence.',
            stop='Stop on the first invalid sample, runtime, correctness, ownership or Xe result.',
            retention='Keep this fixture through the replay decision. Retire its build and routine output after '
                      'preserving useful samples and recovering the source and recipe from Git.')


def observations(text, stage):
    lines = text.strip().splitlines()
    require(lines and lines[-1] == 'fixture_status=PASS', 'missing closed GDN commit fixture')
    rows = [json.loads(line) for line in lines[:-1]]
    valid = dict(bitwise_state=True, guards=True, status='PASS')
    if stage == 'smoke':
        require(rows == [dict(valid, kind='decode_commit_smoke', keep_cases=11, rejected=4)],
                'missing accepted-prefix and rejection checks')
        return rows[0], [], []
    proof = dict(valid, kind='decode_commit_graph_validation', dependent_reader=True,
                 layers=2 if stage == 'graph-smoke' else LAYERS)
    if stage == 'graph-smoke':
        require(rows == [proof], 'missing live accepted-length or reader checks')
        return rows[0], [], []

    process = int(stage)
    require(len(rows) == 2 + 2 * (ROUNDS + 1) * len(ACCEPTED) * len(ENDPOINTS) and rows[-1] == proof,
            'incomplete clean samples or bitwise state checks')
    clock, samples = rows[0], rows[1:-1]
    empty = clock['clock_pair_ms']
    require(clock['kind'] == 'decode_commit_clock' and clock['process'] == process and math.isfinite(empty) and empty > 0,
            'invalid GDN replay clock control')
    expected = [(length, endpoint, r, ('fused', 'state')[(process + r + 1 + slot) % 2])
                for length in ACCEPTED for endpoint in ENDPOINTS for r in range(-1, ROUNDS) for slot in range(2)]
    for sample, identity in zip(samples, expected, strict=True):
        require((sample['kind'], sample['process'], sample['layers'], sample['replays'])
                == ('decode_commit_sample', process, LAYERS, REPLAYS)
                and tuple(sample[k] for k in ('accepted', 'endpoint', 'round', 'schedule')) == identity,
                'the GDN replay order or work changed')
        elapsed = sample['wall_ms']
        require(math.isfinite(elapsed) and elapsed >= 100 and elapsed >= 100 * empty,
                'ineligible GDN replay sample duration')
    return dict(proof, clock_pair_ms=empty), samples, []


def decision(processes):
    identities = {(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}
    require(len(identities) == len(STAGES), 'require independent GDN fixture processes')
    cells, eligible = [], []
    for length in ACCEPTED:
        passes = []
        for endpoint in ENDPOINTS:
            blocks = []
            for process in processes[2:]:
                by_round = {i: {} for i in range(ROUNDS)}
                for sample in process['samples']:
                    if sample['round'] >= 0 and (sample['accepted'], sample['endpoint']) == (length, endpoint):
                        by_round[sample['round']][sample['schedule']] = sample['wall_ms']
                ratios = [pair['state'] / pair['fused'] for pair in by_round.values()]
                blocks.append(dict(stage=process['stage'], time_ratio_median=statistics.median(ratios),
                                   faster_pairs=sum(r < 1 for r in ratios)))
            faster = all(b['time_ratio_median'] < 1 and b['faster_pairs'] >= 3 for b in blocks)
            cells.append(dict(accepted=length, endpoint=endpoint, processes=blocks, faster=faster))
            passes.append(faster)
        if all(passes):
            eligible.append(length)
    return dict(cells=cells, eligible_accepted_lengths=eligible, model_speed_qualified=False)


def experiment():
    ctx = basis.core.source.device.load_module('gdn_commit_fixture', window4.__file__)
    ctx.ROOT, ctx.KEY, ctx.BUILD = ROOT, KEY, ROOT / 'fixture-build'
    ctx.STAGES, ctx.ARGS, ctx.PLAN, ctx.CANDIDATE = STAGES, ARGS, PLAN, SOURCE
    ctx.FIXTURE_PATCH, ctx.PROJECTED_FIXTURE_SHA256 = FIXTURE_PATCH, FIXTURE_SHA256
    ctx.observations, ctx.decision = observations, decision
    previous_inputs = ctx.inputs

    def inputs(revision):
        fields, parent, overlay = previous_inputs(revision)
        require((bank.P / THIS).read_bytes() == validation.git('show', revision + ':' + THIS),
                'commit the exact GDN graph comparison controller')
        return dict(fields, graph_controller_sha256=bank.sha(bank.P / THIS)), parent, overlay

    ctx.inputs = inputs
    return ctx.experiment()


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', 'build', *STAGES),
            'select one planned GDN commit stage with the pinned interpreter')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        experiment().main(action)
