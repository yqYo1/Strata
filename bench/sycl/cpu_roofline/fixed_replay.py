#!/usr/bin/env python3
"""Select and measure fixed native CPU expert work from a closed DFlash2 capture."""

import fcntl
import hashlib
import itertools
import json
import math
import os
from contextlib import ExitStack
from pathlib import Path
import re
import statistics
import struct
import sys

sys.dont_write_bytecode = True
import iq3_pair as recipe
import cpu_roofline as calibration
import cpu_work_census as census
import measurement_guards as guards
import measurement_owner as owned

P, B = recipe.P, recipe.B
ROOT = B / 'cpu-fixed-expert-replay-v1'
BUILD = ROOT / 'build'
RESULT = recipe.RESULT.with_name('cpu-fixed-expert-replay-current.json')
CAPTURE_COMMIT = 'b28a9372bc1943812a87d170402435cc1c7425f0'
CAPTURE_KEY = 'dflash2_long_routing_holdout_v1'
PROFILE = 'data/expert-profile.bin'
ROUTE = struct.Struct('<ii10i40s')
SELECTED = '931fa301815eb3824492e10c571fcd0e63d1f3124ff9d09a3b93df305c080933'
PROTOCOL = (
    'Six physical-core counts, with the caller participating only in the six-core pool arm. '
    'Use the same real expert weights, seeded native activations and ordered jobs throughout. '
    'The scan reads an independent contiguous buffer equal to the unique weight footprint. '
    'Match worker cores, caller placement, first touch and caller participation between workloads. '
    'Three independent process rounds per cell, five scored batches per process. '
    'Hashing, allocation, quantizing initial activations, output validation and warmup precede timing. '
    'Production pool scheduling, GU, hidden quantization and Down are timed. '
    'Logical weight bytes and the sequential-read reference are component evidence.'
)
REQUIRED = ('bench/sycl/cpu_roofline/main.cpp', 'src/kernels/cpu/pool.cpp',
            'src/kernels/cpu/native_expert.cpp', 'src/kernels/cpu/iq_avx2.cpp')
PROJECT = (*recipe.PROJECT, 'tools/sycl/cpu_roofline.py', 'tools/sycl/cpu_work_census.py', PROFILE)
CHECK_ORDER = [(0, cores, mode) for cores in (1, 6) for mode in ('pool', 'scan')]
ORDER = [(round_id, cores, mode)
         for round_id, counts in enumerate((range(1, 7), range(6, 0, -1), (3, 6, 1, 5, 2, 4)))
         for cores in counts for mode in (('scan', 'pool') if round_id == 1 else ('pool', 'scan'))]
LOCALITY_ARMS = {f'{layout}-{batch}': (layout, batch) for batch in (4, 5) for layout in ('hot', 'rotate')}
LOCALITY_PROTOCOL = (
    'Keep the first eight ordered CPU jobs from each of the two held-out width-two layer batches, '
    'their production packed weights, seeded activations and five pinned workers with a reserved caller. '
    'Allocate four identical copies in each process. Compare reusing one copy with reading each copy in '
    'turn across four otherwise identical submissions. Validate actual work, exact serial outputs, guards, '
    'and observed worker rows and calls outside the timed processes. Three counterbalanced independent '
    'pairs per format, with the existing five scored batches per process and no CPU service observer. '
    'Report whole-pass and gate/up times separately and retain every pair, including mixed or flat results. '
    'This tests address reuse sensitivity of the fixed work. Dynamic claim timing and physical DRAM bytes '
    'are separate questions, and the component does not qualify a model speedup.'
)
LOCALITY_MODE = False
LOCALITY_PAGES = False
LOCALITY_PAGE_BYTES = 2 << 20
LOCALITY_PAGE_SYSFS = Path('/sys/kernel/mm/transparent_hugepage')
CONTENTION_MODE = False
CONTENTION_PASSES = 80
CONTENTION_REFERENCE = 'cfcfd400e5b774f63fb354e9e691be28c9e62aa6'
CONTENTION_LAUNCH = B / 'dflash2-seeded-qsa-127k-v1' / 'record.json'
CONTENTION_ENV = {'STRATA_IQ3_PAIR': '1', 'STRATA_IQ2_PAIR': '1',
                  'STRATA_IQ_SINGLE_EXACT': '0', 'STRATA_CPU_SERVICE': '0'}
CONTENTION_POOL = 'src/kernels/cpu/pool.cpp'
CONTENTION_SPANS = {'quiet': 0, 'cached': 256 << 10, 'stream': 128 << 20}
CONTENTION_BLOCKS = (
    ('quiet', 'stream', 'cached'), ('cached', 'quiet', 'stream'), ('stream', 'cached', 'quiet'),
    ('stream', 'quiet', 'cached'), ('cached', 'stream', 'quiet'),
)
CONTENTION_PROTOCOL = (
    'Reuse all eight held-out routing batches, model weight slices and seeded native activations. '
    'Bind the CPU source and expert selectors to the measured AOT build. '
    'Keep four pool workers and a reserved caller pinned to the same five physical cores. '
    'On the sixth physical core, compare no contender, 256 KiB of cached AVX2 reads and '
    '128 MiB of AVX2 reads using the identical scan instructions. '
    'Verify placement, checksums, guards and serial outputs. Measure five independent ordered '
    'blocks of all three arms. Each process measures five batches of exactly 80 full passes. '
    'Require the original one-second floor and at least 80 percent contender CPU coverage. '
    'Report whole-pass and gate/up latency ratios within each block. Require stream latency '
    'above cached and quiet in at least four blocks and both geometric means above one to '
    'advance the footprint sensitivity hypothesis. Process CPU includes the contender. '
    'The result is a fixed-work shared-memory sensitivity screen. Cache and TLB effects '
    'remain possible. Physical RAM or PCIe bytes and model throughput require separate evidence.'
)
SMT_MODE = False
SMT_COUNTS = (5, 7, 10)
SMT_BLOCKS = (SMT_COUNTS, (7, 10, 5), (10, 5, 7))
SMT_FORMATS = ((18, 20), (21, 20), (22, 20))
SMT_BUDGETS = dict(run_wall=70, run_cpu=660)
SMT_SELECTED = '85c063ab6c1fdb2c10f9c18592aed9de6908cee053fd419d03d003ac3ba5dfc7'
SMT_PROTOCOL = (
    'Compare five physical-core workers with seven or ten workers pinned to those same five cores. '
    'Keep caller participation on its own core and reserve its sibling from the pool. Use the same four windows '
    'and the three measured Gate/Up formats with IQ4_NL Down, seeded activations, packed weights and decode '
    'IQ2/IQ3 pair selectors in every arm. '
    'Require exact outputs, guards, all CPU affinity masks and fixed work. In each process measure '
    'the original mixed-format pass first, then the four batches per Gate/Up format separately. '
    'Score five samples per cell in each process across three balanced blocks. Preserve total, Gate/Up and Down '
    'clocks for each cell. Advance a worker count only when mixed-format whole-pass time improves '
    'in all three blocks. Per-format timings diagnose the result. This is a CPU replay without concurrent GPU work.'
)
SCHEDULE_ARMS = ('split', 'by-expert')
SCHEDULE_SHAPES = ((0, 0), (18, 2), (18, 4), (21, 2), (21, 4))
SCHEDULE_MODE = False
PUBLICATION_MODE = False
HANDOFF_MODE = False
PREFIX_HELP_MODE = False
IQ3_SIGNS_MODE = False
IQ3_SIGN_ARMS = ('stock', 'table', 'expanded')
IQ3_SIGN_SELECTOR = dict(zip(IQ3_SIGN_ARMS, ('0', '1', 'expanded')))
IQ3_SIGN_CMAKE = '-DSTRATA_CPU_IQ3XXS_SIGN_TEST=ON'
IQ3_SIGN_POOL_TARGET = 'cpu_service_pool_test'
IQ3_SIGN_EVIDENCE = 'ff88ddd5e939c5b608396f7072dcf31af4ab9606'
IQ3_WIDTH_SIGN_EVIDENCE = 'fa2f92d4a16807026f165681599cacf518132dcb'
IQ3_WIDTH_SIGN_FOLLOWUP = '1167eb3fd3418db4ab89ad87fc9f52e7ffe0cfc2'
IQ3_TABLE_WIDTH_TWO = 'table-width2-expanded'
HANDOFF_ARMS = ((6, 'handoff-split'), (5, 'handoff-split'), (5, 'handoff-expert'), (5, 'handoff-early'))
PREFIX_HELP_ARMS = ((5, 'handoff-early'), (6, 'handoff-prefix-help'))
SCHEDULE_PROTOCOL = (
    'Replay the same eight held-out width-two and width-four batches with six physical cores and the '
    'DFlash2 decode IQ3 pair selection. Use the same compiled expert arithmetic, inputs, weights and '
    'pool in both arms. Compare the current row-split Gate/Up and Down phases against one complete '
    'expert per claim. The latter keeps the intermediate on the worker and retires all claims before '
    'the caller proceeds. Prove identical row outputs, guards, total work and affinity. Measure whole '
    'passes, with five scored samples and three counterbalanced independent pairs. In each process, '
    'time the full replay first, then each captured Gate/Up format and verifier width separately. '
    'Require by-expert to be faster in all three paired medians for the proposed scope. A shape '
    'passing alone permits a scoped follow-up. A broad follow-up requires the full replay and every '
    'shape to pass. These are CPU scheduling screens.'
)
need, sha, git = recipe.need, owned.sha, recipe.git


def locality_page_policy():
    paths = ('enabled', 'defrag', 'hugepages-2048kB/enabled', 'hpage_pmd_size')
    policy = {name: (LOCALITY_PAGE_SYSFS / name).read_text().strip() for name in paths}
    policy['base_page_bytes'] = os.sysconf('SC_PAGE_SIZE')
    need(policy['base_page_bytes'] == 4096 and int(policy['hpage_pmd_size']) == LOCALITY_PAGE_BYTES,
         'the locality page-size comparison requires 4 KiB base and 2 MiB PMD pages')
    return policy


def select_locality(pages=False):
    global ROOT, BUILD, RESULT, PROTOCOL, CHECK_ORDER, ORDER, LOCALITY_MODE, LOCALITY_PAGES, LOCALITY_ARMS
    LOCALITY_MODE = True
    LOCALITY_PAGES = pages
    name = 'cpu-fixed-expert-pages' if pages else 'cpu-fixed-expert-locality'
    ROOT = B / (name + '-v1')
    BUILD = ROOT / 'build'
    RESULT = recipe.RESULT.with_name(name + '-current.json')
    layouts = ('4k', 'thp') if pages else ('hot', 'rotate')
    LOCALITY_ARMS = {f'{layout}-{batch}': (layout, batch) for batch in (4, 5) for layout in layouts}
    PROTOCOL = (
        'Use the original two held-out width-two Gate/Up batches with the measured DFlash2 pair selectors. '
        'Both arms rotate through four identical packed weight banks and use the same PMD-aligned mapping layout. '
        'Change only the process-local page advice. Require zero huge backing in the base-page arm and at least '
        '90 percent in the THP arm before and after every process. No sysfs settings change. '
        'Charge first-touch setup outside timing. Keep worker affinity, serial outputs, guards and the original '
        'five scored batches per process with a one-second floor. Use three counterbalanced fresh pairs per format. '
        'A format advances when THP lowers whole-pass time in all three pairs. This is a fixed-work page-size '
        'sensitivity screen with no concurrent GPU work. Serving startup, physical memory traffic and model '
        'performance require a separate comparison.'
    ) if pages else LOCALITY_PROTOCOL
    CHECK_ORDER = [(0, 5, mode) for mode in LOCALITY_ARMS]
    ORDER = [(round_id, 5, f'{layout}-{batch}')
             for round_id, batches in enumerate(((4, 5), (5, 4), (4, 5)))
             for batch in batches
             for layout in (layouts[::-1] if round_id == 1 else layouts)]


def select_contention():
    global ROOT, BUILD, RESULT, PROTOCOL, CHECK_ORDER, ORDER, CONTENTION_MODE
    CONTENTION_MODE = True
    ROOT = B / 'cpu-fixed-expert-contention-v1'
    BUILD = ROOT / 'build'
    RESULT = recipe.RESULT.with_name('cpu-fixed-expert-contention-current.json')
    PROTOCOL = CONTENTION_PROTOCOL
    CHECK_ORDER = [(0, 4, arm) for arm in CONTENTION_SPANS]
    ORDER = [(block, 4, arm) for block, arms in enumerate(CONTENTION_BLOCKS) for arm in arms]


def select_smt():
    global ROOT, BUILD, RESULT, PROTOCOL, CHECK_ORDER, ORDER, SMT_MODE
    SMT_MODE = True
    ROOT = B / 'cpu-fixed-expert-smt-v1'
    BUILD = ROOT / 'build'
    RESULT = recipe.RESULT.with_name('cpu-fixed-expert-smt-current.json')
    PROTOCOL = SMT_PROTOCOL
    CHECK_ORDER = [(0, count, 'pool') for count in SMT_COUNTS]
    ORDER = [(block, count, 'pool') for block, counts in enumerate(SMT_BLOCKS) for count in counts]


def select_schedule():
    global ROOT, BUILD, RESULT, PROTOCOL, CHECK_ORDER, ORDER, SCHEDULE_MODE
    SCHEDULE_MODE = True
    ROOT = B / 'cpu-fixed-expert-schedule-v2'
    BUILD = ROOT / 'build'
    RESULT = recipe.RESULT.with_name('cpu-fixed-expert-schedule-current.json')
    PROTOCOL = SCHEDULE_PROTOCOL
    CHECK_ORDER = [(0, 6, mode) for mode in SCHEDULE_ARMS]
    ORDER = [(round_id, 6, mode) for round_id, arms in
             enumerate((SCHEDULE_ARMS, SCHEDULE_ARMS[::-1], SCHEDULE_ARMS)) for mode in arms]


def select_publication():
    global PUBLICATION_MODE, ROOT, BUILD, RESULT, PROTOCOL, CHECK_ORDER, ORDER
    select_schedule()
    PUBLICATION_MODE = True
    ROOT = B / 'cpu-fixed-expert-publication-v1'
    BUILD = ROOT / 'build'
    RESULT = recipe.RESULT.with_name('cpu-fixed-expert-publication-current.json')
    PROTOCOL = (
        'On the four captured width-four layers, reserve the caller and run five pinned workers. '
        'Check a one-epoch by-expert schedule with the actual first-pair dependency prefix, '
        'zero dependencies, and the full batch. Compare callback-after-prefix and callback-after-all. '
        'Prove the caller sees the completed prefix exactly, every job returns exactly the serial bits '
        'at retirement, the callback fires once per epoch, and the original guards and placement hold. '
        'No GPU execution or timing. Leave the complete original replay descriptor unchanged.'
    )
    CHECK_ORDER = [(0, 5, 'publication')]
    ORDER = []


def select_handoff():
    global HANDOFF_MODE, ROOT, BUILD, RESULT, PROTOCOL, CHECK_ORDER, ORDER
    select_schedule()
    HANDOFF_MODE = True
    ROOT = B / 'cpu-fixed-expert-handoff-v1'
    BUILD = ROOT / 'build'
    RESULT = recipe.RESULT.with_name('cpu-fixed-expert-handoff-current.json')
    PROTOCOL = (
        'Use only the four captured width-four batches, with all original jobs, rows and packed weights. '
        'Keep five pinned workers in every arm. Compare stock with caller participation, stock with a '
        'reserved caller, by-expert with a reserved caller, and by-expert early publication with a reserved '
        'caller. Time both format cells separately, with five samples in each of three independent '
        'counterbalanced blocks. The early callback records the actual first-pair readiness clock. '
        'Record the remaining host time through pool retirement without GPU work. '
        'Keep exact output, guard, affinity, work, sample floor and timer-overhead checks. '
        'A format is eligible for an overlap trial only if its early whole-pass time less its measured '
        'post-publication tail beats the six-core stock time in all three blocks. '
        'This ideal headroom is a CPU-only necessary condition and includes no GPU split or submission cost.'
    )
    CHECK_ORDER = [(0, *arm) for arm in HANDOFF_ARMS]
    ORDER = [(round_id, *arm) for round_id, arms in enumerate(
        (HANDOFF_ARMS, HANDOFF_ARMS[::-1], HANDOFF_ARMS[2:] + HANDOFF_ARMS[:2])) for arm in arms]


def select_prefix_help():
    global PREFIX_HELP_MODE, HANDOFF_ARMS, ROOT, BUILD, RESULT, PROTOCOL, CHECK_ORDER, ORDER
    select_handoff()
    PREFIX_HELP_MODE = True
    HANDOFF_ARMS = PREFIX_HELP_ARMS
    ROOT = B / 'cpu-fixed-expert-prefix-help-v1'
    BUILD = ROOT / 'build'
    RESULT = recipe.RESULT.with_name('cpu-fixed-expert-prefix-help-current.json')
    PROTOCOL = (
        'Replay the four captured width-four layers with the same five pinned workers and expert jobs. '
        'Compare a reserved caller with one that claims only first-pair jobs before the same early callback. '
        'Check captured, empty and complete prefixes, callback count, exact output, guards and affinity. '
        'Measure first-pair readiness and full retirement separately for each format, using five eligible '
        'samples per process across three independent pairs with reversed order in the second block. '
        'A format advances when readiness improves in at least two pairs with a paired geometric mean '
        'below one and geometric mean full retirement time at most equal to the control. '
        'These CPU-only timings exclude GPU submission and overlap.'
    )
    CHECK_ORDER = [(0, *arm) for arm in HANDOFF_ARMS]
    ORDER = [(round_id, *arm) for round_id, arms in enumerate(
        (HANDOFF_ARMS, HANDOFF_ARMS[::-1], HANDOFF_ARMS)) for arm in arms]


def select_iq3_signs(variant):
    global IQ3_SIGNS_MODE, ROOT, BUILD, RESULT, PROTOCOL, CHECK_ORDER, ORDER, IQ3_SIGN_ARMS, IQ3_SIGN_SELECTOR
    IQ3_SIGNS_MODE = True
    ROOT = B / f'cpu-fixed-expert-{variant}-v1'
    BUILD = ROOT / 'build'
    RESULT = recipe.RESULT.with_name(f'cpu-fixed-expert-{variant}-current.json')
    PROTOCOL = (
        'Time eight original captured routing batches with five pinned CPU workers and a reserved caller. '
        'Use identical production row splitting, seeded activations and packed weights. Compare ordinary '
        'decode, paired Gate/Up with table signs, and the same pair with expanded signs in three cyclic blocks. '
        'Require exact guarded outputs and dispatch row counts, plus the same-build phase fixture for each selector. '
        'Time the mixed replay and both width-two and width-four IQ3_XXS shapes without dispatch auditing. '
        'Require every paired Gate/Up and whole-pool ratio below one for a repeatable gain in a cell. '
        'Judge table versus stock, expansion versus table, and expansion versus stock separately. '
        'Use the mixed result to decide whether either selector warrants a model comparison.'
    )
    if variant == 'iq3xxs-width-signs':
        IQ3_SIGN_ARMS = ('stock', 'width4-table', 'width2-expanded', 'by-width')
        IQ3_SIGN_SELECTOR = {mode: '0' if mode == 'stock' else mode for mode in IQ3_SIGN_ARMS}
        PROTOCOL = (
            'Keep the eight original routed batches, packed model weights, seeded activations and five pinned '
            'workers with the caller reserved. Compare stock, table at width four, expansion at width two and '
            'their combination in four cyclic blocks. Bind paired and expanded NT1 rows to the actual replay widths '
            'in a separate audit per arm. Require matching output and guard checks and same-build prefill/decode '
            'phase checks. Measure the mixed pass and independent width-two and width-four IQ3_XXS cells with '
            'counters off. Compare each arm to stock and the combined arm to each individual arm. Report all '
            'pairs. An improvement in a cell requires faster Gate/Up and whole-pool time in every block. '
            'This is a CPU component gate for a later independent model comparison.'
        )
    if variant == 'iq3xxs-retained-table':
        IQ3_SIGN_ARMS = ('table', IQ3_TABLE_WIDTH_TWO)
        IQ3_SIGN_SELECTOR = {'table': '1', IQ3_TABLE_WIDTH_TWO: IQ3_TABLE_WIDTH_TWO}
        PROTOCOL = (
            'Compare the retained table signs with expansion at width two only. Keep table signs at every other '
            'decode width and preserve stock prefill. Use four independent pairs in ABBA arm-order rotation, the '
            'original eight routed batches, seeded activations, packed weights and five pinned workers. Require '
            'identical outputs and exact expanded row counts in the untimed audit. The audited pool fixture '
            'must cover prefill, both observed widths and the existing other-width selection. No route audit in '
            'timing. Require all four width-two pool and Gate/Up comparisons to improve. Report mixed and '
            'unchanged-width timing separately. This qualifies only an independent native model comparison.'
        )
        blocks = (IQ3_SIGN_ARMS, IQ3_SIGN_ARMS[::-1], IQ3_SIGN_ARMS[::-1], IQ3_SIGN_ARMS)
    else:
        blocks = tuple(IQ3_SIGN_ARMS[i:] + IQ3_SIGN_ARMS[:i] for i in range(len(IQ3_SIGN_ARMS)))
    CHECK_ORDER = [(0, 5, arm) for arm in IQ3_SIGN_ARMS]
    ORDER = [(round_id, 5, arm) for round_id, block in enumerate(blocks) for arm in block]


def atomic_json(path, data):
    pending = path.with_suffix('.tmp')
    recipe.write(pending, data)
    pending.replace(path)


def fixture_from_capture():
    path = recipe.RESULT.relative_to(P).as_posix()
    capture = json.loads(git(P, 'show', CAPTURE_COMMIT + ':' + path))[CAPTURE_KEY]
    process, = capture['processes']
    need(capture['stage'] == 'closed' and capture['passed'] and not capture['active']
         and capture['ownership_closed'] and process['passed'] and process['complete']
         and process['native_exit_code'] == 0 and process['ownership_closed'] and not process['fresh_faults'],
         'closed qualified held-out capture required')
    case = Path(capture['plans'][0]['root'])
    execution = json.loads((case / 'execution.json').read_text())
    need(not execution['active'] and execution['commands'] and
         all(owned.closed(c) and c['exit_code'] == 0 for c in execution['commands']),
         'capture execution ownership')
    trace = case / 'expert-routing.dat'
    observed = process['routes']
    need(trace.stat().st_size == observed['routing_bytes'] <= 64 << 20
         and sha(trace) == observed['routing_sha256'], 'original routing capture changed')
    assets = capture['routing_metadata']
    profile = P / PROFILE
    original_profile = git(P, 'show', capture['source_commit'] + ':' + PROFILE)
    need(sha(profile) == hashlib.sha256(original_profile).hexdigest() == assets['profile_sha256'],
         'tracked profile differs from the original capture')
    need(Path(assets['manifest']) == calibration.METADATA and sha(calibration.METADATA) == assets['manifest_sha256'],
         'original native format manifest changed')
    membership = census.expected_membership(profile)
    need(hashlib.sha256(b''.join(x.to_bytes(64, 'little') for x in membership)).hexdigest()
         == observed['membership_sha256'], 'captured resident-expert membership')
    format_rows = census.manifest_formats(assets['manifest'])
    formats = SMT_FORMATS if SMT_MODE else SMT_FORMATS[:2]
    layers = [r for r in calibration.formats() if (r['gu'], r['down']) in formats]
    layer_ids = [r['layer'] for r in layers]
    need(layer_ids == ([0, 17, 2] if SMT_MODE else [0, 17]), 'first matching native layer for each format')
    log_path = case / 'engine.stderr'
    need(log_path.stat().st_size <= 1 << 20, 'unbounded original routing log')
    log = log_path.read_text()
    headers = list(re.finditer(r'^strata serve: prompt (\d+) tokens[^\n]*$', log, re.M))
    samples = process['evidence']['samples']
    need(len(headers) == len(samples) == 5 and
         all(int(h[1]) == s['prompt_tokens'] for h, s in zip(headers, samples)), 'capture request bounds')
    windows = re.findall(r'^strata trace: window (\d+) (\d+)$',
                         log[headers[-2].end():headers[-1].start()], re.M)
    positions, widths = map(list, zip(*((int(pos), int(w)) for pos, w in windows), strict=True))
    need(len(widths) == observed['windows'] and sum(widths) == observed['target_rows']
         and sum(widths) - len(widths) == samples[-1]['drafts_offered']
         and (positions[0], widths[0]) == (samples[-1]['prompt_tokens'] - 1, 1)
         and all(1 <= w <= 4 and 0 <= p <= 262144 - w for p, w in zip(positions, widths))
         and all(1 <= b - a <= w for a, b, w in zip(positions, positions[1:], widths)),
         'capture verifier window conservation')
    selected = []
    for width in (2, 4):
        matching = [i for i, value in enumerate(widths) if value == width]
        need(len(matching) >= 4, 'insufficient windows at selected width')
        selected.extend(matching[len(matching) * q // 4] for q in (1, 3))
    suffix = trace.stat().st_size - sum(widths) * 48 * ROUTE.size
    need(suffix >= 0 and suffix % ROUTE.size == 0, 'capture trace extent')
    offsets = list(itertools.accumulate(widths, initial=0))
    blocks = []
    with trace.open('rb') as stream:
        for window in sorted(selected):
            width = widths[window]
            for layer in layer_ids:
                stream.seek(suffix + (offsets[window] * 48 + layer * width) * ROUTE.size)
                jobs = {}
                for t in range(width):
                    actual_layer, fanout, *ids, weights = ROUTE.unpack(stream.read(ROUTE.size))
                    need((actual_layer, fanout) == (layer, 10) and weights == bytes(40)
                         and len(set(ids)) == 10 and all(0 <= e < 512 for e in ids),
                         'invalid original batch routing row')
                    for expert in ids:
                        if not (membership[layer] >> expert) & 1:
                            jobs.setdefault(expert, []).append(t)
                blocks.append(dict(window=window, width=width, layer=layer, fmt=format_rows[layer],
                                   jobs=list(jobs.items())))
    encoded = json.dumps(blocks, separators=(',', ':'))
    digest = hashlib.sha256(encoded.encode()).hexdigest()
    need(digest == (SMT_SELECTED if SMT_MODE else SELECTED), 'ordered replay selection changed')
    if SMT_MODE:
        original = json.dumps([b for b in blocks if b['layer'] in (0, 17)], separators=(',', ':'))
        need(hashlib.sha256(original.encode()).hexdigest() == SELECTED, 'original eight replay batches changed')
    unique = {(b['layer'], e) for b in blocks for e, _ in b['jobs']}
    return dict(capture=dict(commit=CAPTURE_COMMIT, key=CAPTURE_KEY, trace_sha256=observed['routing_sha256']),
                descriptor_sha256=digest, blocks=encoded, layers=layers,
                unique_blobs=len(unique), unique_bytes=sum(format_rows[l][2] for l, _ in unique),
                jobs=sum(len(b['jobs']) for b in blocks),
                entries=sum(len(rows) for b in blocks for _, rows in b['jobs']),
                logical_bytes=sum(b['fmt'][2] * len(b['jobs']) for b in blocks))


def native_descriptor(fixture):
    layers = fixture['layers']
    text = ['strata-expert-replay-v2' if len(layers) == 3 else 'strata-expert-replay-v1']
    for layer in layers:
        values = [layer[k] for k in ('gu', 'down', 'blob_bytes', 'gate', 'up', 'down_offset')]
        text.append(' '.join(map(str, values)) + ' ' + json.dumps(layer['shard'], ensure_ascii=False))
    ordinal = {layer['layer']: i for i, layer in enumerate(layers)}
    for block in json.loads(fixture['blocks']):
        jobs = block['jobs']
        text.append(f"{block['window']} {block['width']} {ordinal[block['layer']]} {len(jobs)}")
        text.extend(' '.join(map(str, (expert, len(rows), *rows))) for expert, rows in jobs)
    return '\n'.join(text) + '\n'


def weights(fixture):
    layers = {r['layer']: r for r in fixture['layers']}
    unique = sorted({(b['layer'], e) for b in json.loads(fixture['blocks']) for e, _ in b['jobs']})
    identities = {r['shard']: recipe.identity(r['shard']) for r in layers.values()}
    digest = hashlib.sha256()
    total = 0
    with ExitStack() as stack:
        streams = {p: stack.enter_context(Path(p).open('rb', buffering=0)) for p in identities}
        for layer, expert in unique:
            row = layers[layer]
            for offset, size in ((row['gate'], row['gu_bytes']), (row['up'], row['gu_bytes']),
                                 (row['down_offset'], row['down_bytes'])):
                start = offset + expert * size
                need(0 <= start <= identities[row['shard']]['bytes'] - size, 'expert shard slice bounds')
                data = os.pread(streams[row['shard']].fileno(), size, start)
                need(len(data) == size, 'short expert shard slice')
                digest.update(data)
                total += size
    need(len(unique) == fixture['unique_blobs'] and total == fixture['unique_bytes'] and
         all(recipe.identity(path) == identity for path, identity in identities.items()), 'fixed weight extent or identity')
    return dict(shards=identities, sha256=digest.hexdigest(), bytes=total)


def contention_projection(source, revision):
    changed = git(P, 'diff', '--name-status', '--no-renames', source, revision, '--',
                  'src/kernels/cpu', 'include', 'third_party/ggml').decode().splitlines()
    recovered = {CONTENTION_POOL}
    excluded = []
    for line in changed:
        status, name = line.split('\t', 1)
        is_header = name.startswith('include/')
        need((is_header and status in ('A', 'D', 'M')) or (name == CONTENTION_POOL and status == 'M'),
             'the replay overlay must cover the actual CPU sources')
        if status == 'A':
            excluded.append(name)
        else:
            recovered.add(name)
    return {name: git(P, 'show', source + ':' + name) for name in sorted(recovered)}, sorted(excluded)


def prepare():
    need(not ROOT.exists() and not RESULT.exists(), 'one fresh replay plan')
    revision = git(P, 'rev-parse', 'HEAD').decode().strip()
    need(git(recipe.GGML, 'rev-parse', 'HEAD').decode().strip() == recipe.GGML_REV, 'pinned GGML source')
    project = recipe.pins(P, revision, PROJECT)
    ggml = recipe.pins(recipe.GGML, recipe.GGML_REV, ('ggml',))
    fixture = fixture_from_capture()
    if IQ3_SIGNS_MODE:
        prior = json.loads(git(P, 'show', f'{IQ3_SIGN_EVIDENCE}:{recipe.RESULT.relative_to(P)}'))
        prior = prior['cpu_iq3xxs_sign_expansion_v1']
        need(prior['stage'] == 'closed' and prior['complete'] and prior['passed']
             and prior['ownership_closed'] and not prior['active'] and len(prior['processes']) == 6
             and len(prior['decision']['cells']) == 8
             and all(cell['component_gain_qualified'] for cell in prior['decision']['cells']),
             'recover the six-process IQ3_XXS sign-expansion component result')
        if 'by-width' in IQ3_SIGN_ARMS:
            evidence = RESULT.with_name('cpu-fixed-expert-iq3xxs-signs-current.json').relative_to(P)
            original = json.loads(git(P, 'show', f'{IQ3_WIDTH_SIGN_EVIDENCE}:{evidence}'))
            need(original['stage'] == 'closed' and original['ownership_closed'] and not original['active']
                 and original['fixture'] == fixture and len(original['processes']) == 12
                 and original['iq3_sign_result'][1]['comparisons'][2]['eligible']
                 and original['iq3_sign_result'][2]['comparisons'][0]['eligible'],
                 'recover the separate width-two expansion and width-four table results')
        if IQ3_TABLE_WIDTH_TWO in IQ3_SIGN_ARMS:
            evidence = RESULT.with_name('cpu-fixed-expert-iq3xxs-width-signs-current.json').relative_to(P)
            original = json.loads(git(P, 'show', f'{IQ3_WIDTH_SIGN_FOLLOWUP}:{evidence}'))
            need(original['stage'] == 'closed' and original['ownership_closed'] and not original['active']
                 and original['fixture'] == fixture and original['iq3_sign_result'][1]['comparisons'][1]['eligible'],
                 'recover the exact audited width-two expansion result')
    if HANDOFF_MODE:
        relative = (RESULT.parent / 'cpu-fixed-expert-schedule-current.json').relative_to(P)
        prior = json.loads(git(P, 'show', f'b4500d7f5:{relative}'))
        need(prior['stage'] == 'closed' and prior['ownership_closed'] and not prior['active']
             and prior['fixture'] == fixture
             and [(x['gu'], x['eligible']) for x in prior['schedule_result']['shapes']
                  if x['width'] == 4] == [(18, True), (21, True)], 'width-four scheduling evidence changed')
    weight_pin = weights(fixture)
    need(sha(recipe.SDK) == recipe.SDK_SHA, 'pinned SDK manifest changed')
    allowed = json.loads(recipe.SDK.read_text())
    need(len(allowed) == 10945 and all(sha(p) == h for p, h in allowed.items()), 'SDK input drift')
    env = dict(PATH='/usr/bin:/bin', HOME='/home/yayoi', LANG='C.UTF-8', LC_ALL='C.UTF-8',
               LD_LIBRARY_PATH='/opt/intel/oneapi/compiler/2026.2/lib', OMP_NUM_THREADS='1',
               STRATA_IQ_SINGLE_EXACT='0', STRATA_IQ3_PAIR='0', STRATA_CPU_SERVICE='0',
               TMPDIR=str(ROOT / 'tmp'), XDG_CACHE_HOME=str(ROOT / 'cache'))
    if SCHEDULE_MODE:
        env['STRATA_IQ3_PAIR'] = '1'
    if SMT_MODE:
        env.update(STRATA_IQ2_PAIR='1', STRATA_IQ3_PAIR='1')
    if LOCALITY_PAGES:
        env.update(STRATA_IQ2_PAIR='1', STRATA_IQ3_PAIR='1')
        page_policy = locality_page_policy()
    if CONTENTION_MODE:
        result_path = recipe.RESULT.relative_to(P).as_posix()
        results = json.loads(git(P, 'show', CONTENTION_REFERENCE + ':' + result_path))
        recorded = results['dflash2_seeded_qsa_127k_v1']
        build = results['dflash2_seeded_qsa_ordered_aot_native_v1']
        launch = json.loads(CONTENTION_LAUNCH.read_text())
        template = launch['environment_template']
        template_sha = hashlib.sha256(json.dumps(template, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        source = recorded['arms']['control']['native_source_commit']
        need(recorded['decision']['request_advance'] and recorded['ownership_closed']
             and launch['arms'] == recorded['arms'] and launch['decision'] == recorded['decision']
             and template_sha == recorded['environment_template_sha256']
             and build['native_base_commit'] == source
             and build['binaries']['strata'] == recorded['arms']['aot']['binary']
             and not any(name.startswith(('src/kernels/cpu/', 'include/', 'third_party/ggml/'))
                         for name in build['projection']['overlays'])
             and all(template.get(key) == value for key, value in CONTENTION_ENV.items()),
             'the fixed contention replay must use the measured AOT CPU source and selectors')
        projected, excluded = contention_projection(source, revision)
        env.update(CONTENTION_ENV)
    allowed.update(recipe.host_inventory(env)['files'])
    tools = {str(Path(p).resolve()): sha(p) for p in
             (recipe.CC, recipe.CXX, '/usr/bin/cmake', '/usr/bin/ninja', '/usr/bin/ldd', sys.executable)}
    allowed.update(tools)
    for directory in Path('/usr/share').glob('cmake-*/Modules'):
        allowed.update({str(p.resolve()): sha(p) for p in directory.rglob('*') if p.is_file()})
    ROOT.mkdir(mode=0o700)
    for name in ('cache', 'tmp'):
        (ROOT / name).mkdir()
    external = ROOT / 'external-inputs.json'
    atomic_json(external, allowed)
    target = ROOT / 'replay.txt'
    target.write_text(native_descriptor(fixture))
    header = '#pragma once\n\n#define GGML_VERSION "0.24.0"\n#define GGML_COMMIT  "3cf03257f"\n'
    row = dict(stage='prepared', source_commit=revision, project_inputs=project, ggml_inputs=ggml,
               machine=calibration.machine(), tools=tools, environment=env, fixture=fixture, weights=weight_pin,
               metadata_sha256=sha(calibration.METADATA), ggml_revision=recipe.GGML_REV, protocol=PROTOCOL,
               replay_input_sha256=sha(target), order=[list(c) for c in ORDER],
               check_order=[list(c) for c in CHECK_ORDER],
               external_inputs=dict(path=str(external), sha256=sha(external), files=len(allowed)),
               generated_expected={str(BUILD / 'ggml/src/ggml-version.h'): hashlib.sha256(header.encode()).hexdigest()},
               configure=['/usr/bin/cmake', '-S', str(P / 'bench/sycl/cpu_roofline'), '-B', str(BUILD),
                          '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
                          '-DCMAKE_C_COMPILER=' + recipe.CC, '-DCMAKE_CXX_COMPILER=' + recipe.CXX,
                          '-DCMAKE_EXE_LINKER_FLAGS=-Wl,-t', '-DGGML_CCACHE=OFF',
                          '-DSTRATA_GGML_DIR=' + str(recipe.GGML)],
               build=['/usr/bin/cmake', '--build', str(BUILD), '--target', 'cpu_roofline', '--parallel', '4'],
               budgets=dict(build_wall=300, run_wall=60 if SCHEDULE_MODE else 45,
                            run_cpu=300 if SCHEDULE_MODE and not PUBLICATION_MODE else 180,
                            build_rss=8 << 30, run_rss=2 << 30,
                            text=4 << 20, file=64 << 20, total=384 << 20),
               processes=[], active=False, ownership_closed=True, gpu_executed=False)
    if LOCALITY_MODE:
        row['observer_environment'] = dict(env, STRATA_CPU_SERVICE='1')
    if LOCALITY_PAGES:
        row['page_policy'] = page_policy
    if CONTENTION_MODE:
        overlay = ROOT / 'native-overlay'
        for name, content in projected.items():
            path = overlay / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            row['generated_expected'][str(path)] = hashlib.sha256(content).hexdigest()
        row['configure'].append('-DSTRATA_CPU_REPLAY_SOURCE_OVERLAY=' + str(overlay))
        row['configure'].append('-DSTRATA_CPU_EXPERT_SCHEDULE_TEST=OFF')
        row['contention_reference'] = dict(record=CONTENTION_REFERENCE, pool_source=source,
                                           native_source=build['native_source_commit'], selectors=CONTENTION_ENV,
                                           environment_template_sha256=template_sha,
                                           excluded_live_headers=excluded)
    if SCHEDULE_MODE:
        row['configure'].append('-DSTRATA_CPU_EXPERT_SCHEDULE_TEST=ON')
        row['schedule_shapes'] = [list(shape) for shape in scheduling_shapes(fixture)]
    if SMT_MODE:
        row['budgets'].update(SMT_BUDGETS)
        row['smt_shapes'] = [list(shape) for shape in smt_shapes(fixture)]
    if IQ3_SIGNS_MODE:
        row['configure'].append(IQ3_SIGN_CMAKE)
        row['build'].insert(row['build'].index('--parallel'), IQ3_SIGN_POOL_TARGET)
        row['schedule_shapes'] = [list(shape) for shape in scheduling_shapes(fixture) if shape[0] in (0, 18)]
        row['iq3_sign_selectors'] = IQ3_SIGN_SELECTOR
        row['iq3_sign_evidence_commit'] = IQ3_SIGN_EVIDENCE
        if 'by-width' in IQ3_SIGN_ARMS:
            row['iq3_width_sign_evidence_commit'] = IQ3_WIDTH_SIGN_EVIDENCE
        if IQ3_TABLE_WIDTH_TWO in IQ3_SIGN_ARMS:
            row['iq3_width_sign_evidence_commit'] = IQ3_WIDTH_SIGN_FOLLOWUP
        row['budgets'].update(run_wall=60, run_cpu=300)
    save(row)
    print('Prepared fixed CPU replay; commit the plan before compiling.', flush=True)


def save(row):
    atomic_json(ROOT / 'record.json', row)
    atomic_json(RESULT, recipe.compact(row))


def load():
    row = json.loads((ROOT / 'record.json').read_text())
    relative = RESULT.relative_to(P).as_posix()
    need(RESULT.read_bytes() == git(P, 'show', 'HEAD:' + relative)
         and json.loads(RESULT.read_text()) == recipe.compact(row), 'commit exact replay state first')
    need(recipe.pins(P, row['source_commit'], PROJECT) == row['project_inputs']
         and recipe.pins(recipe.GGML, recipe.GGML_REV, ('ggml',)) == row['ggml_inputs'], 'replay source changed')
    need(row['machine'] == calibration.machine() and all(sha(p) == h for p, h in row['tools'].items())
         and row['metadata_sha256'] == sha(calibration.METADATA), 'machine, tool or model manifest changed')
    target = ROOT / 'replay.txt'
    need(sha(target) == row['replay_input_sha256'] and target.read_text() == native_descriptor(row['fixture'])
         and row['check_order'] == [list(c) for c in CHECK_ORDER]
         and row['order'] == [list(c) for c in ORDER] and row['protocol'] == PROTOCOL, 'replay input or plan drift')
    if LOCALITY_MODE:
        need(row['environment']['STRATA_CPU_SERVICE'] == '0'
             and row['observer_environment'] == dict(row['environment'], STRATA_CPU_SERVICE='1'),
             'separate clean and observed worker envelopes required')
    if LOCALITY_PAGES:
        need(row['page_policy'] == locality_page_policy()
             and all(row['environment'][name] == value for name, value in CONTENTION_ENV.items()),
             'the page policy or measured decode arithmetic changed')
    if SMT_MODE:
        need(all(row['environment'][key] == value for key, value in CONTENTION_ENV.items())
             and row['smt_shapes'] == [list(shape) for shape in smt_shapes(row['fixture'])]
             and all(row['budgets'][k] == v for k, v in SMT_BUDGETS.items()),
             'fixed decode arithmetic, timing shapes and budgets required for the SMT comparison')
    if CONTENTION_MODE:
        overlay = ROOT / 'native-overlay'
        projected, excluded = contention_projection(row['contention_reference']['pool_source'], row['source_commit'])
        need(row['contention_reference']['record'] == CONTENTION_REFERENCE
             and row['contention_reference']['selectors'] == CONTENTION_ENV
             and row['contention_reference']['excluded_live_headers'] == excluded
             and row['configure'][-2] == '-DSTRATA_CPU_REPLAY_SOURCE_OVERLAY=' + str(overlay)
             and row['configure'][-1] == '-DSTRATA_CPU_EXPERT_SCHEDULE_TEST=OFF'
             and all((overlay / name).read_bytes() == content and
                     row['generated_expected'][str(overlay / name)] == hashlib.sha256(content).hexdigest()
                     for name, content in projected.items())
             and all(row['environment'][key] == value for key, value in CONTENTION_ENV.items()),
             'measured AOT pool settings changed during the contention experiment')
    if SCHEDULE_MODE:
        need(row['environment']['STRATA_IQ3_PAIR'] == '1'
             and row['environment']['STRATA_IQ_SINGLE_EXACT'] == row['environment']['STRATA_CPU_SERVICE'] == '0'
             and row['configure'][-1] == '-DSTRATA_CPU_EXPERT_SCHEDULE_TEST=ON'
             and row['schedule_shapes'] == [list(shape) for shape in scheduling_shapes(row['fixture'])]
             and row['budgets']['run_wall'] == 60
             and row['budgets'].get('run_cpu', 180) == (180 if PUBLICATION_MODE else 300),
             'fixed decode scheduling inputs')
    if IQ3_SIGNS_MODE:
        need(row['environment']['STRATA_IQ_SINGLE_EXACT'] == row['environment']['STRATA_IQ3_PAIR']
             == row['environment']['STRATA_CPU_SERVICE'] == '0'
             and row['iq3_sign_selectors'] == IQ3_SIGN_SELECTOR
             and row['configure'][-1] == IQ3_SIGN_CMAKE and IQ3_SIGN_POOL_TARGET in row['build']
             and row['schedule_shapes'] == [list(shape) for shape in scheduling_shapes(row['fixture'])
                                            if shape[0] in (0, 18)]
             and row['iq3_sign_evidence_commit'] == IQ3_SIGN_EVIDENCE,
             'fixed IQ3 signs source, selectors and timing shapes')
        if 'by-width' in IQ3_SIGN_ARMS:
            need(row['iq3_width_sign_evidence_commit'] == IQ3_WIDTH_SIGN_EVIDENCE,
                 'fixed width-scoped sign evidence')
        if IQ3_TABLE_WIDTH_TWO in IQ3_SIGN_ARMS:
            need(row['iq3_width_sign_evidence_commit'] == IQ3_WIDTH_SIGN_FOLLOWUP,
                 'fixed original CPU width-two replay evidence')
    return row


def verify_binary(row):
    proof = row['build_evidence']['compiler_inputs']
    binary = row['binary']
    need(sha(proof['path']) == proof['sha256'] and Path(binary['path']).stat().st_size == binary['bytes']
         and sha(binary['path']) == binary['sha256']
         and all(sha(p) == h for p, h in row['runtime_inputs'].items()), 'replay build or runtime inputs changed')
    need(sha(ROOT / 'replay.txt') == row['replay_input_sha256'] and
         all(recipe.identity(path) == identity for path, identity in row['weights']['shards'].items()),
         'route descriptor or model shard identity changed')
    if IQ3_SIGNS_MODE:
        pool = row['iq3_sign_pool_binary']
        need(Path(pool['path']).stat().st_size == pool['bytes'] and sha(pool['path']) == pool['sha256'],
             'same-build prefill/decode phase fixture changed')


def locality_summary(fixture, mode, by_kind, timed):
    layout, batch = LOCALITY_ARMS[mode]
    source = json.loads(fixture['blocks'])[batch]
    gu, down, blob_bytes = source['fmt']
    jobs = source['jobs'][:8]
    entries = sum(len(rows) for _, rows in jobs)
    expected = dict(kind='locality_input', layout=layout, batch=batch, gu=gu, down=down, jobs=8,
                    entries=entries, logical_bytes=32 * blob_bytes, allocated_bytes=32 * blob_bytes,
                    address_bytes=(8 if layout == 'hot' else 32) * blob_bytes, serial_output_equal=True)
    need(source['window'] == 4801 and source['width'] == 2 and len(jobs) == 8
         and by_kind['locality_input'] == [expected] and not by_kind['replay_input'],
         'locality decoded work or address footprint changed')
    result = dict(locality=expected)
    pages = by_kind['locality_pages']
    if LOCALITY_PAGES:
        stride = (blob_bytes + 191) // 64 * 64
        mapped = (32 * stride + LOCALITY_PAGE_BYTES - 1) // LOCALITY_PAGE_BYTES * LOCALITY_PAGE_BYTES
        need([p['stage'] for p in pages] == ['before', 'after'] and all(
            p['mapped_bytes'] == mapped and 0 <= p['huge_bytes'] <= mapped
            and p['huge_bytes'] % LOCALITY_PAGE_BYTES == 0
            and (p['huge_bytes'] * 10 >= mapped * 9 if layout == 'thp' else p['huge_bytes'] == 0)
            for p in pages), 'actual page-size coverage or layout changed')
        result['locality_pages'] = pages
    else:
        need(not pages, 'unexpected locality page-size data')
    if timed:
        need(not by_kind['locality_workers'], 'profile observer active in a clean timing arm')
    else:
        profile, = by_kind['locality_workers']
        counts = profile['slots']
        need(profile['passes'] == 32 and {v['slot'] for v in counts} == {0, 1, 2, 3, 4, 64}
             and len(counts) == 6 and all(v['calls'] > 0 and 0 < v['rows'] <= v['token_rows'] <= 2 * v['rows']
                                         and 0 <= v['cpu_ns'] <= v['wall_ns'] + 1_000_000 for v in counts),
             'missing or inconsistent observed CPU workers')
        host, = (v for v in counts if v['slot'] == 64)
        need(host['calls'] == 32 * 4 * 8, 'the caller may only quantize the hidden rows')
        result['worker_census'] = profile
    return result


def scheduling_shapes(fixture):
    blocks = json.loads(fixture['blocks'])
    shapes = []
    for gu, width in SCHEDULE_SHAPES[1:]:
        matching = [b for b in blocks if (b['fmt'][0], b['width']) == (gu, width)]
        need(len(matching) == 2, 'two captured batches required per scheduling shape')
        jobs = sum(len(b['jobs']) for b in matching)
        byte_count = sum(b['fmt'][2] * len(b['jobs']) for b in matching)
        shapes.append((gu, width, byte_count, jobs))
    need(sum(s[2] for s in shapes) == fixture['logical_bytes']
         and sum(s[3] for s in shapes) == fixture['jobs'], 'shape work must cover the full schedule')
    if HANDOFF_MODE:
        return [shape for shape in shapes if shape[1] == 4]
    return [(0, 0, fixture['logical_bytes'], fixture['jobs']), *shapes]


def smt_shapes(fixture):
    blocks = json.loads(fixture['blocks'])
    shapes = []
    for gu, down in SMT_FORMATS:
        matching = [batch for batch in blocks if tuple(batch['fmt'][:2]) == (gu, down)]
        need(len(matching) == 4, 'four captured batches required per SMT format')
        jobs = sum(len(batch['jobs']) for batch in matching)
        byte_count = sum(batch['fmt'][2] * len(batch['jobs']) for batch in matching)
        shapes.append((gu, 0, byte_count, jobs))
    need(sum(shape[2] for shape in shapes) == fixture['logical_bytes']
         and sum(shape[3] for shape in shapes) == fixture['jobs'], 'SMT format work does not cover the fixture')
    return [(0, 0, fixture['logical_bytes'], fixture['jobs']), *shapes]


def summaries(row, text, mode, cores, timed):
    rows = [json.loads(line) for line in text.splitlines()]
    by_kind = {kind: [v for v in rows if v['kind'] == kind]
               for kind in ('replay_placement', 'replay_input', 'timer_check', 'sample', 'closed',
                            'locality_input', 'locality_workers', 'locality_pages', 'iq3_sign_replay')}
    need(sum(map(len, by_kind.values())) == len(rows) and
         by_kind['closed'] == [dict(kind='closed', passed=True)] and rows[-1] == by_kind['closed'][0],
         'complete CPU replay output required')
    fixture = row['fixture']
    host, *available = row['machine']['physical_cpus']
    host_works = cores == 6 or SMT_MODE
    threads = cores + int(SMT_MODE)
    if SMT_MODE:
        topology = {cpu: (package, core) for cpu, package, core in row['machine']['topology']}
        siblings = [cpu for cpu in sorted(topology) if cpu not in (host, *available)
                    and topology[cpu] != topology[host]]
        need(len(available) == len(siblings) == 5
             and {topology[cpu] for cpu in siblings} == {topology[cpu] for cpu in available},
             'one pinned sibling per worker core required')
        workers = [*available, *siblings][:cores]
    else:
        workers = available[:min(cores, 5)]
    placement, = by_kind['replay_placement']
    need(placement['host_cpu'] == host and placement['workers'] == workers
         and placement['caller_computes'] == host_works, 'replay caller and worker placement')
    result = dict(mode=mode, cores=cores, placement=placement)
    if IQ3_SIGNS_MODE:
        proof, = by_kind['iq3_sign_replay']
        batches = json.loads(fixture['blocks'])
        counts = {width: sum(len(tokens) == 1 for batch in batches
                             if batch['fmt'][0] == 18 and batch['width'] == width
                             for _, tokens in batch['jobs']) for width in (2, 4)}
        nt1 = sum(counts.values())
        selector = IQ3_SIGN_SELECTOR[mode]
        table = {'1': nt1, 'width4-table': counts[4], 'by-width': counts[4],
                 IQ3_TABLE_WIDTH_TWO: counts[4]}.get(selector, 0)
        expanded = {'expanded': nt1, 'width2-expanded': counts[2], 'by-width': counts[2],
                    IQ3_TABLE_WIDTH_TWO: counts[2]}.get(selector, 0)
        expected_rows = 0 if timed else nt1 * 640
        need(cores == 5 and nt1 == 97 and proof['selector'] == selector and proof['audit'] is (not timed)
             and type(proof['output_fnv64']) is int and 0 <= proof['output_fnv64'] < 1 << 64
             and proof['nt1_rows'] == expected_rows
             and proof['pair_rows'] == (0 if timed else (table + expanded) * 640)
             and proof['expanded_rows'] == (0 if timed else expanded * 640),
             'IQ3_XXS production Gate/Up work or output proof differs')
        result['iq3_sign_replay'] = proof
    else:
        need(not by_kind['iq3_sign_replay'], 'unexpected IQ3 sign replay evidence')
    schedule = mode in SCHEDULE_ARMS or HANDOFF_MODE or IQ3_SIGNS_MODE
    early = mode in ('handoff-early', 'handoff-prefix-help')
    if schedule:
        expected_schedule = 'iq3-signs' if IQ3_SIGNS_MODE else mode
        valid_cores = 5 if IQ3_SIGNS_MODE else 6
        need(((cores, mode) in HANDOFF_ARMS if HANDOFF_MODE else cores == valid_cores)
             and all(v.get('schedule') == expected_schedule for v in
             by_kind['replay_input'] + by_kind['timer_check'] + by_kind['sample']),
             'wrong decode expert schedule')
    if mode in LOCALITY_ARMS:
        need(cores == 5, 'locality replay requires five pinned workers')
        result.update(locality_summary(fixture, mode, by_kind, timed))
    else:
        need(not by_kind['locality_input'] and not by_kind['locality_workers'] and not by_kind['locality_pages'],
             'unexpected locality records')
    if mode == 'pool' or schedule:
        actual, = by_kind['replay_input']
        expected = {k: fixture[k] for k in ('jobs', 'entries', 'logical_bytes', 'unique_blobs', 'unique_bytes')}
        batch_count = 4 * len(fixture['layers'])
        if HANDOFF_MODE:
            batches = [batch for batch in json.loads(fixture['blocks']) if batch['width'] == 4]
            batch_count = len(batches)
            expected.update(jobs=sum(len(batch['jobs']) for batch in batches),
                            entries=sum(len(rows) for batch in batches for _, rows in batch['jobs']),
                            logical_bytes=sum(len(batch['jobs']) * batch['fmt'][2] for batch in batches))
        need(all(actual[k] == n for k, n in expected.items())
             and actual['batches'] == batch_count and actual['threads'] == threads and actual['host_works'] == host_works
             and actual['serial_output_equal'] and actual['verified_affinity'], 'pool replay conservation or numerics')
    else:
        need(not by_kind['replay_input'], 'unexpected expert work in the read control')
    samples = by_kind['sample']
    timings = by_kind['timer_check']
    if not timed:
        need(not timings and not samples, 'unexpected timed check')
        return result
    if mode in LOCALITY_ARMS:
        byte_count, visits, label = result['locality']['logical_bytes'], 32, 'locality'
    elif mode == 'pool' or schedule:
        byte_count, visits, label = fixture['logical_bytes'], fixture['jobs'], 'replay'
    else:
        byte_count, visits, label = fixture['unique_bytes'], 1, 'scan'
    cases = [(0, 0, byte_count, visits)]
    if schedule:
        cases = row['schedule_shapes']
    if SMT_MODE:
        cases = row['smt_shapes']
    need(len(timings) == len(cases) and len(samples) == 5 * len(cases), 'scored replay sample count')
    cells = []
    for i, (gu, width, byte_count, visits) in enumerate(cases):
        timer = timings[i]
        cell_samples = samples[5*i:5*(i+1)]
        need(0 < timer['query_s'] * (6 if early else 1) < timer['fastest_pass_s'] * .001,
             'timer overhead admission')
        if schedule or SMT_MODE:
            need(all((v.get('gu'), v.get('width'), v.get('mode'), v.get('threads')) == (gu, width, label, threads)
                     for v in (timer, *cell_samples)), 'wrong measured replay shape')
        if label == 'locality':
            need(timer['mode'] == label and all(v['layout'] == result['locality']['layout']
                 for v in (timer, *cell_samples)), 'wrong locality timing arm')
        for rep, sample in enumerate(cell_samples):
            repeats = sample['iterations']
            need(sample['mode'] == label and sample['threads'] == threads
                 and sample['rep'] == rep and sample['attempt'] == 0 and 0 < repeats < 1000000
                 and sample['requested_bytes'] == repeats * byte_count and sample['visits'] == repeats * visits
                 and math.isfinite(sample['wall_s']) and sample['wall_s'] >= 1
                 and math.isfinite(sample['cpu_s'])
                 and 0 <= sample['host_cpu_s'] <= sample['cpu_s'] + .005
                 and sample['host_cpu_s'] <= sample['wall_s'] + .005, 'replay timing or work admission')
            if label != 'scan':
                phases = [sample[k] for k in ('gu_s', 'q_s', 'down_s')]
                need(all(math.isfinite(v) and v >= 0 for v in phases) and sum(phases) <= sample['wall_s'] + .001,
                     'bounded disjoint pool stage times')
                if early or mode in ('by-expert', 'handoff-expert'):
                    need(phases == [0, 0, 0], 'by-expert work has no disjoint stage clocks')
            if early:
                prefix, tail = sample['prefix_s'], sample['tail_s']
                need(sample['publications'] == 2 * repeats and 0 < prefix < sample['wall_s']
                     and 0 < tail and prefix + tail <= sample['wall_s'] + 1e-8,
                     'invalid early-publication timing or call count')
        cell = dict(gu=gu, width=width, median_s_per_pass=statistics.median(
            v['wall_s'] / v['iterations'] for v in cell_samples))
        if SMT_MODE or IQ3_SIGNS_MODE:
            for clock in ('gu_s', 'down_s'):
                cell[clock] = statistics.median(s[clock] / s['iterations'] for s in cell_samples)
        if IQ3_SIGNS_MODE:
            need(cell['gu_s'] > 0, 'missing IQ3 signs Gate/Up service time')
        if early:
            cell.update(prefix_s_per_pass=statistics.median(s['prefix_s'] / s['iterations'] for s in cell_samples),
                        tail_s_per_pass=statistics.median(s['tail_s'] / s['iterations'] for s in cell_samples),
                        ideal_s_per_pass=statistics.median((s['wall_s'] - s['tail_s']) / s['iterations']
                                                          for s in cell_samples))
        cells.append(cell)
    if schedule:
        result.update(schedule_cells=cells, shape_timers=timings[1:])
    if SMT_MODE:
        result.update(smt_cells=cells, shape_timers=timings[1:])
    return dict(result, samples=samples, timer=timings[0], median_s_per_pass=cells[0]['median_s_per_pass'])


def publication_summary(row, text):
    records = [json.loads(line) for line in text.splitlines()]
    host, *available = row['machine']['physical_cpus']
    placement = dict(kind='replay_placement', host_cpu=host, workers=available[:5], caller_computes=False)
    expected = []
    for batch in json.loads(row['fixture']['blocks']):
        if batch['width'] != 4:
            continue
        jobs = batch['jobs']
        expected.append(dict(kind='publication_input', jobs=len(jobs), gu=batch['fmt'][0],
            prefix_jobs=sum(rows[0] < 2 for _, rows in jobs), logical_bytes=batch['fmt'][2] * len(jobs),
            cases=8, bitwise=True))
    need(len(expected) == 4 and sum(v['jobs'] for v in expected) == 137
         and sum(v['logical_bytes'] for v in expected) == 308249600
         and records == [placement, *expected, dict(kind='closed', passed=True)],
         'CPU publication placement, captured work or readiness proof changed')
    return dict(placement=placement, slices=expected, gpu_executed=False)


def contention_summary(row, text, mode, cores, timed):
    replay_lines, contender = [], []
    for line in text.splitlines():
        payload = json.loads(line)
        if payload['kind'] == 'contender':
            contender.append(payload)
        else:
            replay_lines.append(line)
    activity, = contender
    parsed = summaries(row, '\n'.join(replay_lines), 'pool', cores, timed)
    physical_cpus = row['machine']['physical_cpus']
    need(cores == 4 and len(set(physical_cpus[:6])) == 6 and activity['arm'] == mode
         and activity['span_bytes'] == CONTENTION_SPANS[mode], 'wrong fixed-work contention arm')
    wall, cpu = activity['wall_s'], activity['thread_cpu_s']
    if mode == 'quiet':
        need(activity['cpu'] == -1 and (activity['passes'], wall, cpu) == (0, 0, 0),
             'quiet replay started a contender')
    else:
        need(activity['cpu'] == physical_cpus[5] and activity['passes'] > 0
             and math.isfinite(wall) and math.isfinite(cpu) and wall > 0
             and .8 * wall <= cpu <= wall + .005, 'contender did not cover a reserved physical core')
    if timed:
        samples = parsed['samples']
        need(all(s['iterations'] == CONTENTION_PASSES and s['gu_s'] > 0 for s in samples),
             'fixed contention pass count or gate/up clock changed')
        if mode != 'quiet':
            need(wall + .005 >= sum(s['wall_s'] for s in samples), 'contender did not cover the timed replay')
        parsed['median_gu_s_per_pass'] = statistics.median(s['gu_s'] / s['iterations'] for s in samples)
    return dict(parsed, mode=mode, contender=activity)


def contention_result(measured):
    need([(row['round'], row['cores'], row['mode']) for row in measured] == ORDER,
         'incorrect independent contention block order')
    pairs = []
    for i, order in enumerate(CONTENTION_BLOCKS):
        start = i * len(order)
        rows = {row['mode']: row for row in measured[start:start + len(order)]}
        pairs.append({f'{a}_over_{b}': dict(
            replay=rows[a]['median_s_per_pass'] / rows[b]['median_s_per_pass'],
            gate_up=rows[a]['median_gu_s_per_pass'] / rows[b]['median_gu_s_per_pass'])
            for a, b in (('cached', 'quiet'), ('stream', 'quiet'), ('stream', 'cached'))})
    means = {k: statistics.geometric_mean(pair[k]['replay'] for pair in pairs) for k in pairs[0]}
    stream = ('stream_over_cached', 'stream_over_quiet')
    consistent = sum(all(pair[key]['replay'] > 1 for key in stream) for pair in pairs)
    return dict(pairs=pairs, replay_geomean=means, blocks_stream_slower=consistent,
                footprint_sensitivity=consistent >= 4 and all(means[key] > 1 for key in stream),
                hardware_saturation_qualified=False)


def execute(stage):
    row = load()
    expected = dict(build='prepared', check='built', measure='checked')
    need(row['stage'] == expected[stage] and not row['active'] and row['ownership_closed'],
         'close and commit the preceding stage before advancing')
    need(len(row['processes']) == (len(CHECK_ORDER) if stage == 'measure' else 0), 'unexpected prior replay cases')
    scope = ROOT / ('owned-' + stage)
    need(not scope.exists(), 'inspect the prior owned stage; no retry')

    def persist():
        atomic_json(ROOT / 'execution.json', dict(stage=stage, active=bool(owner.active), commands=owner.commands))

    owner = owned.Owner(scope, persist=persist)

    def run(label, argv, *, build=False, observe=False, environment=None):
        env = environment if environment is not None else (
            row['observer_environment'] if observe else row['environment'])
        entry, out, err = owner.run(label, argv, env, ROOT,
            wall=row['budgets']['build_wall' if build else 'run_wall'],
            rss_cap=row['budgets']['build_rss' if build else 'run_rss'],
            cpu=1200 if build else row['budgets'].get('run_cpu', 180), text_cap=row['budgets']['text'],
            file_cap=row['budgets']['file'], total_cap=row['budgets']['total'])
        need(owned.closed(entry) and entry['exit_code'] == 0,
             f"{label} failed with exit code {entry['exit_code']}: " + err.read_text(errors='replace')[-1500:])
        return entry, out, err

    try:
        if stage == 'build':
            allowed = recipe.input_map(row)
            run('configure', row['configure'], build=True)
            run('compile', row['build'], build=True)
            run('deps', ['/usr/bin/ninja', '-C', str(BUILD), '-t', 'deps'])
            required = REQUIRED
            if CONTENTION_MODE:
                overlay = ROOT / 'native-overlay'
                required = tuple(str(overlay / name) if name == CONTENTION_POOL else name for name in REQUIRED)
            if IQ3_SIGNS_MODE:
                required += ('src/kernels/cpu/iq_single_avx2.cpp', 'tests/core/cpu_service_pool_test.cpp')
            row['build_evidence'] = recipe.build_check(row, scope, build_root=BUILD, required_units=required,
                                                       expanded_signs=IQ3_SIGNS_MODE)
            if CONTENTION_MODE:
                dependencies = {str((BUILD / line.strip()).resolve()) for line in
                                (scope / 'deps.stdout').read_text().splitlines() if line.startswith('    ') and line.strip()}
                shadowed = {str(P / p.relative_to(overlay)) for p in overlay.rglob('*') if p.is_file()}
                shadowed.update(str(P / name) for name in row['contention_reference']['excluded_live_headers'])
                need(not dependencies & shadowed and str(overlay / 'include/strata/kernels/cpu/pool.hpp') in dependencies,
                     'the compiler used live files outside the sealed CPU source overlay')
            binary = BUILD / 'cpu_roofline'
            row['binary'] = dict(path=str(binary), bytes=binary.stat().st_size, sha256=sha(binary))
            if IQ3_SIGNS_MODE:
                phase_fixture = BUILD / IQ3_SIGN_POOL_TARGET
                row['iq3_sign_pool_binary'] = dict(path=str(phase_fixture), bytes=phase_fixture.stat().st_size,
                                                  sha256=sha(phase_fixture))
            _, out, _ = run('runtime', ['/usr/bin/ldd', str(binary)])
            info = out.read_text()
            row['runtime_inputs'] = {str(Path(p).resolve()): sha(Path(p).resolve())
                                     for p in re.findall(r'(/[^\s]+)', info)}
            need('not found' not in info and row['runtime_inputs'] and
                 not re.search(r'sycl|libze_|libur_|cuda|amdhip', info, re.I)
                 and all(allowed.get(p) == h for p, h in row['runtime_inputs'].items()), 'unpinned CPU runtime')
            row['stage'] = 'built'
        else:
            verify_binary(row)
            need(weights(row['fixture']) == row['weights'], 'original model weight slices changed')
            cases = CHECK_ORDER if stage == 'check' else ORDER
            for i, (round_id, cores, mode) in enumerate(cases):
                verify_binary(row)
                environment = None
                phase_proof = None
                if LOCALITY_PAGES:
                    need(locality_page_policy() == row['page_policy'], 'page policy changed during the comparison')
                if PUBLICATION_MODE:
                    args = ['replay-publication-check', str(ROOT / 'replay.txt')]
                elif IQ3_SIGNS_MODE:
                    environment = dict(row['environment'], STRATA_IQ3_PAIR=IQ3_SIGN_SELECTOR[mode],
                                       STRATA_IQ3_PAIR_AUDIT='1' if stage == 'check' else '0')
                    args = ['replay-iq3-signs', str(ROOT / 'replay.txt'), stage]
                    if stage == 'check':
                        pool = row['iq3_sign_pool_binary']['path']
                        proof, proof_out, proof_err = run(f'phase-{i}', [pool, '0'], environment=environment)
                        checksum = re.fullmatch(r'cpu_service_pool PASS observer=0 formats=7 nt=1\.\.4 cases=28 '
                                                r'checksum_fnv1a64_le=([0-9a-f]{16})', proof_out.read_text().strip())
                        need(checksum is not None and proof_err.stat().st_size == 0,
                             'phase fixture must verify stock prefill and actual decode selection')
                        phase_proof = dict(checksum=checksum[1], owner=recipe.receipt(proof))
                elif CONTENTION_MODE:
                    args = ['replay-contention', str(ROOT / 'replay.txt'), mode, stage]
                elif SMT_MODE:
                    args = ['replay-smt', str(ROOT / 'replay.txt'), str(cores), stage]
                elif mode in LOCALITY_ARMS:
                    layout, batch = LOCALITY_ARMS[mode]
                    args = ['replay-locality', str(ROOT / 'replay.txt'), str(batch), layout, stage]
                elif HANDOFF_MODE:
                    args = ['replay-handoff', str(ROOT / 'replay.txt'), mode, str(cores), stage]
                elif mode in SCHEDULE_ARMS:
                    args = ['replay-schedule', str(ROOT / 'replay.txt'), mode, stage]
                elif mode == 'pool':
                    args = ['replay', str(ROOT / 'replay.txt'), str(cores), stage]
                else:
                    args = ['replay-scan', str(cores), str(row['fixture']['unique_bytes']), stage]
                entry, out, err = run(f'case-{i}', [row['binary']['path'], *args],
                                      observe=LOCALITY_MODE and stage == 'check', environment=environment)
                need(err.stat().st_size == 0, 'replay emitted stderr')
                text = out.read_text()
                if CONTENTION_MODE:
                    data = contention_summary(row, text, mode, cores, stage == 'measure')
                elif PUBLICATION_MODE:
                    data = publication_summary(row, text)
                else:
                    data = summaries(row, text, mode, cores, stage == 'measure')
                if IQ3_SIGNS_MODE:
                    data['environment_sha256'] = recipe.fingerprint(environment)
                    if phase_proof is not None:
                        data['prefill_decode_phase_proof'] = phase_proof
                row['processes'].append(dict(round=round_id, **data, owner=recipe.receipt(entry)))
            if IQ3_SIGNS_MODE:
                need(len({p['prefill_decode_phase_proof']['checksum'] for p in row['processes'][:len(CHECK_ORDER)]}) == 1
                     and len({p['iq3_sign_replay']['output_fnv64'] for p in row['processes']}) == 1,
                     'phase fixture or captured replay output differs across selectors')
            need(weights(row['fixture']) == row['weights'], 'expert weight slices changed during replay')
            if stage == 'check':
                if PUBLICATION_MODE:
                    row.update(stage='closed', complete=True, passed=True, publication_cpu_correctness_qualified=True)
                else:
                    row['stage'] = 'checked'
            else:
                measured = row['processes'][len(CHECK_ORDER):]
                need(len({(x['owner']['pid'], x['owner']['direct_identity']['start_ticks'])
                          for x in measured}) == len(ORDER), 'independent replay process count')
                if LOCALITY_MODE:
                    row['locality_pairs'] = locality_pairs(measured)
                    if LOCALITY_PAGES:
                        row['page_size_decision'] = [dict(batch=batch, eligible=all(
                            p['full_thp_over_4k'] < 1 for p in row['locality_pairs'] if p['batch'] == batch))
                            for batch in (4, 5)]
                elif CONTENTION_MODE:
                    row['contention_result'] = contention_result(measured)
                elif SMT_MODE:
                    row['smt_result'] = smt_result(measured)
                elif PREFIX_HELP_MODE:
                    row['prefix_help_result'] = prefix_help_result(measured)
                elif HANDOFF_MODE:
                    row['handoff_result'] = handoff_result(measured)
                elif SCHEDULE_MODE:
                    row['schedule_result'] = schedule_result(measured)
                elif IQ3_SIGNS_MODE:
                    row['iq3_sign_result'] = iq3_sign_result(measured)
                else:
                    row['medians_s_per_pass'] = {mode: {
                        str(cores): statistics.median(x['median_s_per_pass'] for x in measured
                                                       if x['mode'] == mode and x['cores'] == cores)
                        for cores in range(1, 7)} for mode in ('pool', 'scan')}
                row['stage'] = 'closed'
    except BaseException as error:
        row.update(stage='failed', error=repr(error))
        raise
    finally:
        row.update(active=bool(owner.active), ownership_closed=not owner.active and all(owned.closed(e) for e in owner.commands))
        save(row)
    result = next((row[k] for k in ('locality_pairs', 'contention_result', 'smt_result', 'schedule_result', 'handoff_result', 'prefix_help_result',
                                    'iq3_sign_result', 'medians_s_per_pass')
                   if k in row), {})
    print(row['stage'], result, flush=True)


def locality_pairs(measured):
    def costs(case):
        return (case['median_s_per_pass'], statistics.median(s['gu_s'] / s['iterations'] for s in case['samples']))

    need([(p['round'], p['cores'], p['mode']) for p in measured] == ORDER,
         'incorrect independent locality process order')
    result = []
    baseline, candidate = ('4k', 'thp') if LOCALITY_PAGES else ('hot', 'rotate')
    suffix = f'{candidate}_over_{baseline}'
    for a, b in zip(measured[::2], measured[1::2], strict=True):
        control, trial = (a, b) if a['locality']['layout'] == baseline else (b, a)
        need(control['round'] == trial['round'] and control['locality']['batch'] == trial['locality']['batch']
             and control['locality']['layout'] == baseline and trial['locality']['layout'] == candidate,
             'unpaired locality timing arms')
        full_control, gu_control = costs(control)
        full_trial, gu_trial = costs(trial)
        need(min(full_control, gu_control, full_trial, gu_trial) > 0, 'missing positive locality clocks')
        result.append(dict(round=control['round'], batch=control['locality']['batch'], **{
            f'full_{suffix}': full_trial / full_control, f'gu_{suffix}': gu_trial / gu_control}))
    return result


def smt_result(measured):
    need([(p['round'], p['cores'], p['mode']) for p in measured] == ORDER,
         'incorrect independent SMT block order')
    formats = (0, *(gu for gu, _ in SMT_FORMATS))
    clocks = dict(whole_pass='median_s_per_pass', gu_s='gu_s', down_s='down_s')
    ratios = {count: {gu: [] for gu in formats} for count in SMT_COUNTS[1:]}
    for offset in range(0, len(measured), len(SMT_COUNTS)):
        block = {p['cores']: p for p in measured[offset:offset + len(SMT_COUNTS)]}
        for count, pairs in ratios.items():
            control, candidate = (block[n]['smt_cells'] for n in (SMT_COUNTS[0], count))
            for gu, ref, trial in zip(formats, control, candidate, strict=True):
                need(ref['gu'] == trial['gu'] == gu
                     and all(ref[k] > 0 and trial[k] > 0 for k in clocks.values()), 'missing SMT phase timing')
                pairs[gu].append({name: trial[k] / ref[k] for name, k in clocks.items()})
    return {str(count): dict(block_ratios=pairs[0],
                             per_format_ratios={str(gu): pairs[gu] for gu in formats[1:]},
                             eligible_for_model_replay=all(r['whole_pass'] < 1 for r in pairs[0]))
            for count, pairs in ratios.items()}


def schedule_result(measured):
    ratios = {shape: [] for shape in SCHEDULE_SHAPES}
    for a, b in zip(measured[::2], measured[1::2], strict=True):
        arms = {p['mode']: p['schedule_cells'] for p in (a, b)}
        need(a['round'] == b['round'] and set(arms) == set(SCHEDULE_ARMS), 'unpaired decode expert schedule')
        for shape, control, candidate in zip(SCHEDULE_SHAPES, arms['split'], arms['by-expert'], strict=True):
            need(all((cell['gu'], cell['width']) == shape and cell['median_s_per_pass'] > 0
                     for cell in (control, candidate)), 'unpaired decode scheduling shape')
            ratios[shape].append(candidate['median_s_per_pass'] / control['median_s_per_pass'])
    need(all(len(values) == 3 for values in ratios.values()), 'expected three decode scheduling pairs')
    cells = [dict(gu=gu, width=width, by_expert_over_split=values, eligible=all(v < 1.0 for v in values))
             for (gu, width), values in ratios.items()]
    return dict(by_expert_over_split=cells[0]['by_expert_over_split'],
                eligible=all(cell['eligible'] for cell in cells), shapes=cells[1:])


def handoff_result(measured):
    shapes = []
    width_four_formats = [gu for gu, width in SCHEDULE_SHAPES if width == 4]
    for idx, gu in enumerate(width_four_formats):
        blocks = []
        for start in range(0, len(measured), len(HANDOFF_ARMS)):
            block = measured[start:start + len(HANDOFF_ARMS)]
            arms = {(x['cores'], x['mode']): x['schedule_cells'][idx] for x in block}
            need(set(arms) == set(HANDOFF_ARMS) and len({x['round'] for x in block}) == 1
                 and all((c['gu'], c['width']) == (gu, 4) for c in arms.values()), 'unmatched handoff block')
            stock, reserved, expert, early = [arms[arm] for arm in HANDOFF_ARMS]
            stock_time = stock['median_s_per_pass']
            blocks.append(dict(
                split_caller_s=stock_time, split_reserved_s=reserved['median_s_per_pass'],
                expert_reserved_s=expert['median_s_per_pass'], early_reserved_s=early['median_s_per_pass'],
                readiness_s=early['prefix_s_per_pass'], tail_s=early['tail_s_per_pass'],
                ideal_headroom_s=stock_time - early['ideal_s_per_pass']))
        need(len(blocks) == 3, 'three independent handoff blocks required')
        shapes.append(dict(gu=gu, width=4, blocks=blocks,
                           eligible=all(b['ideal_headroom_s'] > 0 for b in blocks)))
    return shapes


def prefix_help_result(measured):
    formats = (18, 21)
    pairs = {gu: [] for gu in formats}
    for a, b in zip(measured[::2], measured[1::2], strict=True):
        arms = {(x['cores'], x['mode']): x['schedule_cells'] for x in (a, b)}
        need(a['round'] == b['round'] and set(arms) == set(PREFIX_HELP_ARMS), 'unmatched prefix-helper pair')
        reserved, helper = (arms[arm] for arm in PREFIX_HELP_ARMS)
        for gu, control, candidate in zip(formats, reserved, helper, strict=True):
            need(all((cell['gu'], cell['width']) == (gu, 4) for cell in (control, candidate)),
                 'wrong timed prefix-helper format')
            pairs[gu].append(dict(
                ready=candidate['prefix_s_per_pass'] / control['prefix_s_per_pass'],
                retirement=candidate['median_s_per_pass'] / control['median_s_per_pass']))
    results = []
    for gu, trials in pairs.items():
        need(len(trials) == 3, 'three independent prefix-helper pairs required')
        ready = statistics.geometric_mean(pair['ready'] for pair in trials)
        retirement = statistics.geometric_mean(pair['retirement'] for pair in trials)
        results.append(dict(gu=gu, pairs=trials, ready_ratio=ready, retirement_ratio=retirement,
                            eligible=ready < 1 and retirement <= 1 and sum(pair['ready'] < 1 for pair in trials) >= 2))
    return results


def iq3_sign_result(measured):
    by_run = {(p['round'], p['mode']): p['schedule_cells'] for p in measured}
    need(len(by_run) == len(ORDER), 'expected one process per IQ3 sign arm and block')
    comparisons = (('stock', 'table'), ('table', 'expanded'), ('stock', 'expanded'))
    if 'by-width' in IQ3_SIGN_ARMS:
        comparisons = tuple(('stock', mode) for mode in IQ3_SIGN_ARMS[1:]) + (
            ('width4-table', 'by-width'), ('width2-expanded', 'by-width'))
    if IQ3_TABLE_WIDTH_TWO in IQ3_SIGN_ARMS:
        comparisons = (('table', IQ3_TABLE_WIDTH_TWO),)
    blocks = sorted({p['round'] for p in measured})
    results = []
    for i, (gu, width) in enumerate(((0, 0), (18, 2), (18, 4))):
        cell = dict(gu=gu, width=width, comparisons=[])
        for before, after in comparisons:
            paired = [(by_run[block, before][i], by_run[block, after][i]) for block in blocks]
            full = [b['median_s_per_pass'] / a['median_s_per_pass'] for a, b in paired]
            gate = [b['gu_s'] / a['gu_s'] for a, b in paired]
            cell['comparisons'].append(dict(reference=before, candidate=after, pool_ratios=full, gu_ratios=gate,
                pool_geomean=statistics.geometric_mean(full), gu_geomean=statistics.geometric_mean(gate),
                eligible=all(ratio < 1 for ratio in (*full, *gate))))
        results.append(cell)
    return results


if __name__ == '__main__':
    if sys.argv[1:2] in (['--locality'], ['--pages']):
        select_locality(pages=sys.argv.pop(1) == '--pages')
    elif sys.argv[1:2] == ['--contention']:
        sys.argv.pop(1)
        select_contention()
    elif sys.argv[1:2] == ['--smt']:
        sys.argv.pop(1)
        select_smt()
    elif sys.argv[1:2] == ['--schedule']:
        sys.argv.pop(1)
        select_schedule()
    elif sys.argv[1:2] == ['--publication']:
        sys.argv.pop(1)
        select_publication()
    elif sys.argv[1:2] == ['--handoff']:
        sys.argv.pop(1)
        select_handoff()
    elif sys.argv[1:2] == ['--prefix-help']:
        sys.argv.pop(1)
        select_prefix_help()
    elif sys.argv[1:2] in (['--iq3-signs'], ['--iq3-window-signs'], ['--iq3-retained-table']):
        variants = {'--iq3-signs': 'iq3xxs-signs', '--iq3-window-signs': 'iq3xxs-width-signs',
                    '--iq3-retained-table': 'iq3xxs-retained-table'}
        select_iq3_signs(variants[sys.argv.pop(1)])
    stages = ('prepare', 'build', 'check') if PUBLICATION_MODE else ('prepare', 'build', 'check', 'measure')
    need(sys.executable == '/home/yayoi/.local/share/strata-sycl/venv/bin/python3' and len(sys.argv) == 2
         and sys.argv[1] in stages, 'pinned Python and one declared CPU replay stage required')
    with (B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guards.no_model_owners([])
        if sys.argv[1] == 'prepare':
            prepare()
        else:
            execute(sys.argv[1])
