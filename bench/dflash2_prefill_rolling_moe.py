"""Compare copy-only lookahead against the compute-queue MoE upload."""

import fcntl
import hashlib
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_rolling_slot_check as checked
import dflash2_prefill_owned_kv_stage_warmup as reference

bank, basis, require = checked.bank, checked.basis, checked.require
P, B, RESULT, validation = checked.P, checked.B, checked.RESULT, checked.validation
sys.path.insert(0, str(P / 'bench/sycl'))
import build_prefill_mixed_gather as linker


ROOT = B / 'prefill-rolling-moe-stock-v1'
KEY = 'prefill_rolling_moe_stock_v1'
SPLIT_KEY = 'prefill_rolling_moe_split_release_v1'
PRIOR = 'prefill_rolling_moe_v3'
TARGET = 'prefill_rolling_moe'
SOURCE = 'bench/sycl/prefill_rolling_moe.cpp'
HEADER = 'bench/sycl/rolling_copy_queue.hpp'
MANIFEST = 'tests/data/native_experts/iq3_s.txt'
TEMPLATE_TARGET = 'sycl_moe_down_scatter_bench'
THIS = Path(__file__).resolve().relative_to(P).as_posix()
SHAPES = (211, 6640)
SPLIT_ROWS = 8192 + 211
OFFSETS = (3491172096, 3763417856, 3018391296)
SIZES = (524800, 524800, 921600)
PAYLOAD = sum(SIZES)
BANK_GUARD = 256
LIMITS = dict(wall=100, cpu=180, rss_cap=6 << 30, text_cap=4 << 20,
              file_cap=12 << 20, total_cap=160 << 20)
LINE = re.compile(r'rolling MoE PASS rows=(\d+) lookahead=(\d+) uploads=(\d+) bytes=(\d+) '
                  r'fused_gu=(\d+) fused_down=(\d+) copy_group=([01]) '
                  r'wall_s=([0-9.e+-]+) setup_s=([0-9.e+-]+) retire_s=([0-9.e+-]+)'
                  r'(?: pieces=(\d+) final_piece_copies=(\d+))?')
MATH = dict(STRATA_SYCL_PARALLEL_IQ_DEQUANT='1', STRATA_SYCL_PREFILL_NATIVE16='bf16',
            STRATA_SYCL_PREFILL_NATIVE16_BACKEND='vllm', STRATA_SYCL_PREFILL_NATIVE16_VLLM_TILE='auto',
            STRATA_SYCL_PREFILL_GU_SWIGLU='large', STRATA_SYCL_PREFILL_DOWN_SCATTER='large',
            STRATA_SYCL_PREFILL_DOWN_SPLIT_KERNEL='original')


def inputs(revision):
    names = (THIS, SOURCE, HEADER, MANIFEST, checked.THIS, *checked.build.TRANSPORT,
             'bench/sycl/build_prefill_mixed_gather.py', 'tools/sycl/engine_once.py', 'tools/sycl/ur_validation.py')
    data = {}
    for name, raw in bank.stage.source.blobs(P, revision, names):
        require((P / name).read_bytes() == raw, 'commit exact experiment input: ' + name)
        data[name] = hashlib.sha256(raw).hexdigest()
    return data


def source_ranges(speed, local):
    assets = local['model_assets']
    require(bank.signature(assets) == speed['model_assets_sha256'], 'original model asset table differs')
    model, = (Path(path) for path in assets if path.endswith('IQ3_S-00001-of-00002.gguf'))
    manifest, = (Path(path) for path in assets if path.endswith('/native_experts.txt'))
    require(manifest.read_bytes() == (P / MANIFEST).read_bytes(), 'real expert manifest differs')
    layer, = (tuple(map(int, line.split())) for line in manifest.read_text().splitlines() if line.startswith('2 '))
    require(layer == (2, 22, 20, 1887436800, PAYLOAD, *OFFSETS), 'real layer-2 configuration differs')
    before = model.stat()
    ranges = []
    with model.open('rb') as stream:
        for start, size in zip(OFFSETS, SIZES, strict=True):
            stream.seek(start)
            digest = hashlib.sha256()
            remaining = 512 * size
            while remaining:
                data = stream.read(min(remaining, 8 << 20))
                require(data, 'short actual model tensor')
                digest.update(data)
                remaining -= len(data)
            ranges.append(dict(offset=start, bytes=512 * size, sha256=digest.hexdigest()))
    require(file_id(model) == (before.st_ino, before.st_size, before.st_mtime_ns), 'model changed during reading')
    return dict(path=str(model), identity=list(file_id(model)), ranges=ranges, manifest_sha256=bank.sha(manifest))


def file_id(path):
    stat = Path(path).stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def build_plan(parent):
    linker.BUILD = reference.build.ROOT / 'build'
    linker.SOURCE = reference.build.ROOT / 'source'
    database = linker.BUILD / 'compile_commands.json'
    require(bank.sha(database) == parent['configured_files'][str(database)], 'compile recipe changed')
    template, = (e for e in bank.previous.read(database) if e['file'].endswith('/bench/sycl/moe_down_scatter.cpp'))
    compile_args = shlex.split(template['command'])
    at = compile_args.index('-o')
    require(compile_args[at + 2:] == ['-c', template['file']], 'unexpected compile arguments')
    object_ = str(ROOT / 'rolling_moe.o')
    command = [*compile_args[:at], '-MD', '-MF', object_ + '.d', '-o', object_, '-c', str(ROOT / SOURCE)]
    link = subprocess.check_output(['/usr/bin/ninja', '-t', 'commands', TEMPLATE_TARGET],
                                   cwd=linker.BUILD, timeout=20, text=True).splitlines()[-1]
    words = shlex.split(link)
    require(words[:2] == [':', '&&'] and words[-2:] == ['&&', ':'] and
            words.count(compile_args[at + 1]) == words.count(TEMPLATE_TARGET) == 1, 'link recipe changed')
    replacements = {compile_args[at + 1]: object_, TEMPLATE_TARGET: str(ROOT / TARGET)}
    commands = [command, [words[2], '-v', *(replacements.get(w, w) for w in words[3:-2])]]
    overlay = {name: (P / name).read_bytes() for name in (SOURCE, HEADER)}
    allowed = linker.build_inputs(parent, ROOT, overlay, commands)
    archives = {}
    for arg in commands[-1]:
        if arg.endswith(('.a', '.o')) and Path(arg).parent != ROOT:
            path = str((linker.BUILD / arg).resolve())
            require(bank.sha(path) == allowed.get(path), 'retained link artifact changed: ' + path)
            archives[path] = allowed[path]
    return commands, overlay, allowed, archives


def campaign(revision, *, split=False):
    pins = inputs(revision)
    prior = validation.committed(RESULT, (checked.KEY,))
    require(prior['stage'] == 'closed' and prior['passed'] and prior['ownership_closed'] and
            prior['positive_overlap_shapes'] == [1510400, 2662400], 'require closed explicit-copy overlap evidence')
    rolling = validation.committed(RESULT, (PRIOR,))
    require(rolling['stage'] == 'closed' and rolling['ownership_closed'] and not rolling['active'] and
            rolling['proof'] == bank.signature(prior) and
            all(rolling['decision'][str(rows)]['faster_each_pair'] for rows in SHAPES),
            'require the two real-weight readiness comparisons')
    speed = validation.committed(bank.RESULT, (checked.build.TIMING_KEY,))
    local = bank.previous.read(B / checked.build.TIMING_KEY.replace('_', '-') / 'record.json')
    env = local['environment_template']
    require(bank.signature(env) == speed['environment_template_sha256'] and
            all(env[k] == v for k, v in (checked.SAFETY | MATH).items()), 'measured safety or MoE dispatch differs')
    require(checked.guards.driver_guard() == speed['driver'] and checked.BOOT.read_text().strip() == speed['boot'],
            'current Xe platform differs')
    parent = reference.build_reference()
    commands, overlay, allowed, archives = build_plan(parent)
    manifest = speed['runtime_manifest']
    require(bank.sha(manifest['path']) == manifest['sha256'], 'runtime inventory changed')
    providers = bank.previous.read(Path(manifest['path']))
    probe = speed['native_validation_probe']
    required = [checked.SYCL, checked.NEO, checked.build.L0, env['UR_ADAPTERS_FORCE_LOAD'], probe['loader']['path']]
    require(all(bank.sha(p) == providers[str(Path(p).resolve())] for p in required), 'runtime providers differ')
    allowed.update(providers)
    env = {k: env[k] for k in (*checked.RUNTIME_KEYS, *MATH)}
    env.update(CUDA_MODULE_LOADING='EAGER')
    env = checked.engine_once.native_environment({'native_validation_probe': probe}, env)
    asset = source_ranges(speed, local)
    require(asset == rolling['asset'] and archives == rolling['archives'] and
            parent['native_source_commit'] == rolling['native_source_commit'],
            'keep the source weights and production math from the real-weight comparison')
    cases = []
    shapes = SHAPES
    order = (('traced', ('stock', 'overlap')),
             ('clean', ('stock', 'overlap', 'overlap', 'stock', 'stock', 'overlap')))
    if split:
        shapes = (SPLIT_ROWS,)
        order = (('traced', ('stock', 'final-piece', 'overlap')),
                 ('clean', ('stock', 'final-piece', 'overlap', 'overlap', 'stock', 'final-piece',
                            'final-piece', 'overlap', 'stock')))
    for mode, arms in order:
        for rows in shapes:
            for index, arm in enumerate(arms):
                cases.append(dict(label=f'{mode}-{rows}-{index}', mode=mode, rows=rows, arm=arm,
                                  argv=[str(ROOT / TARGET), arm, str(rows), asset['path'], mode]))
    row = dict(source_commit=revision, sources=pins, native_source_commit=parent['native_source_commit'],
               reference_build=bank.signature(bank.builder.compact(parent)), proof=bank.signature(prior),
               rolling_evidence=bank.signature(rolling),
               commands=commands, archives=archives, environment=env, manifest=manifest, probe=probe,
               required=required, boot=speed['boot'], driver=speed['driver'], asset=asset, cases=cases, limits=LIMITS,
               plan='Verify four traced cases, then three independent ordered pairs per shape. '
                    'Each process warms and checks against the ordered production-compatibility upload. '
                    'The clean clock includes 512 actual uploads, paired slot checks, both dequantizations, '
                    'GU and Down dispatch and checked completion. Record queue setup and retirement separately. '
                    'Require >=0.100 s per sample, bitwise stock oracle and matched work. '
                    'A shape advances if all three pairs win in the batch and with queue setup and retirement charged. '
                    'Model throughput needs its own trial.')
    if split:
        stock = validation.committed(RESULT, ('prefill_rolling_moe_stock_v1',))
        census = validation.committed(bank.RESULT, ('dflash2_prefill_rolling_census_model_v2',))
        require(stock['stage'] == 'closed' and stock['ownership_closed'] and not stock['active']
                and stock['asset'] == asset and stock['archives'] == archives
                and stock['native_source_commit'] == parent['native_source_commit']
                and stock['decision']['6640']['faster_each_pair']
                and not stock['decision']['211']['faster_each_pair']
                and census['stage'] == 'closed' and census['passed'] and census['ownership_closed']
                and census['decision']['geometry_verified'], 'require closed matched stock and near-capacity geometry')
        row.update(stock_evidence=bank.signature(stock), census_evidence=bank.signature(census),
                   plan='Trace the same one-slot bank in demand, final-piece and earlier release. '
                        'Both lookahead arms have the same copy-only queue and next-reader wait. '
                        'After one dequantization, all arms execute 8192 fused rows and 211 fallback rows '
                        'per expert in the same order with the same scratch. Only the overlap arms '
                        'move the next H2D. Compare three independent, counterbalanced process blocks. '
                        'Every clean arm needs a >=0.100 s batch, bitwise demand output, matching work '
                        'and quiet validation. Report early versus demand and early versus final-piece '
                        'separately, with all three repeats and queue setup and retirement charged. '
                        'Report absolute savings per checked upload for the model opportunity budget. '
                        'The split component advances only if every early interval wins both comparisons '
                        'with and without those queue costs. Whole-model speed requires separate evidence.')
    return row, parent, overlay, allowed


def save(row):
    result = bank.previous.read(RESULT)
    result[KEY] = row
    bank.stage.write(RESULT, result)


def build(row, parent, overlay, allowed):
    require(row['stage'] == 'prepared' and not ROOT.exists(), 'commit the prepared build and use a fresh root')
    linker.build_fixture(ROOT, TARGET, parent, overlay, row['commands'], allowed,
                         dict(source_inputs_sha256=bank.signature(row['sources'])))
    receipt = bank.previous.read(ROOT / 'record.json')
    require(receipt['complete'] and receipt['ownership_closed'], 'fixture build incomplete')
    save(dict(row, stage='built', binary=receipt['binary'], build_receipt_sha256=bank.sha(ROOT / 'record.json'),
              compile_inputs=len(receipt['compiled']), link_inputs=len(receipt['linked'])))


def run(row, stage, *, split=False):
    expected = 'built' if stage == 'traced' else 'trace-passed'
    require(row['stage'] == expected and bank.sha(ROOT / 'record.json') == row['build_receipt_sha256'], 'prior gate changed')
    receipt = bank.previous.read(ROOT / 'record.json')
    require(receipt['binary'] == row['binary'] and bank.sha(row['binary']['path']) == row['binary']['sha256'] and
            all(bank.sha(p) == h for p, h in (receipt['compiled'] | receipt['linked']).items()),
            'executable or actual build inputs changed')
    traced = stage == 'traced'
    target = ROOT / stage
    target.mkdir(mode=0o700)
    owner = checked.supervision.Owner(target / 'owned', lambda: bank.stage.write(target / 'ownership.json', owner.commands))
    results = []
    row['active'] = True
    save(row)
    try:
        for case in (c for c in row['cases'] if c['mode'] == stage):
            results.append(run_case(case, row, owner, target, traced))
            require(results[-1]['passed'], 'fixture case failed: ' + case['label'])
        row['stage'] = 'trace-passed' if traced else 'closed'
        if not traced:
            row['decision'] = split_decision(results) if split else decisions(results)
    except Exception as error:
        row.update(stage='failed', error=str(error))
        raise
    finally:
        row['active'] = False
        row[stage + '_results'] = results
        row['ownership_closed'] = owner.active is None and all(checked.supervision.closed(e) for e in owner.commands)
        save(row)


def decisions(results):
    def total(v):
        return v['wall_s'] + v['setup_s'] + v['retire_s']

    result = {}
    for rows in SHAPES:
        samples = [v for v in results if v['rows'] == rows]
        require(len(samples) == 6, 'missing clean process pairs')
        ratios, including_queue = [], []
        for a, b in zip(samples[::2], samples[1::2], strict=True):
            pair = {v['arm']: v for v in (a, b)}
            control, ahead = pair['stock'], pair['overlap']
            ratios.append(ahead['wall_s'] / control['wall_s'])
            including_queue.append(total(ahead) / total(control))
        result[str(rows)] = dict(ratios=ratios, geometric_mean=statistics.geometric_mean(ratios),
                                 including_queue_ratios=including_queue,
                                 including_queue_geomean=statistics.geometric_mean(including_queue),
                                 faster_each_pair=all(v < 1 for v in (*ratios, *including_queue)))
    return result


def split_decision(results):
    def total(sample):
        return sample['wall_s'] + sample['setup_s'] + sample['retire_s']

    require(len(results) == 9 and all(r['rows'] == SPLIT_ROWS for r in results), 'missing split comparison blocks')
    blocks = []
    for i in range(0, len(results), 3):
        block = {r['arm']: r for r in results[i:i+3]}
        require(block.keys() == {'stock', 'final-piece', 'overlap'} and all(r['passed'] for r in block.values()),
                'missing a verified split process arm')
        blocks.append(block)
    comparisons = {}
    for arm in ('stock', 'final-piece'):
        batch = [b['overlap']['wall_s'] / b[arm]['wall_s'] for b in blocks]
        whole = [total(b['overlap']) / total(b[arm]) for b in blocks]
        savings = [1e6 * (b[arm]['wall_s'] - b['overlap']['wall_s']) / b['overlap']['copies']
                   for b in blocks]
        total_savings = [1e6 * (total(b[arm]) - total(b['overlap'])) / b['overlap']['copies']
                         for b in blocks]
        comparisons[arm] = dict(batch_ratios=batch, including_queue_ratios=whole,
                                batch_geomean=statistics.geometric_mean(batch),
                                including_queue_geomean=statistics.geometric_mean(whole),
                                saved_us_per_upload=savings, including_queue_saved_us_per_upload=total_savings,
                                faster_each_pair=all(r < 1 for r in (*batch, *whole)))
    return dict(earlier_over=comparisons, candidate_eligible=all(v['faster_each_pair'] for v in comparisons.values()))


def run_case(case, row, owner, target, traced):
    root = target / case['label']
    root.mkdir(mode=0o700)
    env = dict(row['environment'], TMPDIR=str(root), XDG_CACHE_HOME=str(root),
               UR_ENABLE_LAYERS='UR_LAYER_PARAMETER_VALIDATION',
               UR_LOG_VALIDATION='level:warning;flush:warning;output:file,' + str(root / 'validation.log'))
    if traced:
        env.update(LD_DEBUG='libs', UR_ENABLE_LAYERS='UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION',
                   UR_LOG_TRACING='level:info;flush:info;output:file,' + str(root / 'ur.trace'))
    cursor_text = subprocess.check_output(['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'], text=True, timeout=15)
    cursor, = re.findall(r'^-- cursor: (.+)$', cursor_text, re.M)
    observed = dict(label=case['label'], rows=case['rows'], arm=case['arm'])
    source = row['asset']
    try:
        require(list(file_id(source['path'])) == source['identity'], 'model changed before launch')
        entry, out, err = owner.run(case['label'], case['argv'], env, P, **LIMITS)
        require(checked.supervision.closed(entry) and entry['exit_code'] == 0, 'native fixture exit differs')
        proof = validation.preload_evidence(err.read_text(), entry['pid'])
        require(Path(proof['loader']).resolve() == Path(row['probe']['loader']['path']).resolve(), 'native UR loader differs')
        result = LINE.fullmatch(out.read_text().strip())
        require(result, 'missing exact math and dispatch receipt')
        values = result.groups()
        rows, ahead, copies, size, gu, down, group = map(int, values[:7])
        count = case.get('expert_count', 8 if traced else 512)
        fused = count if case['rows'] >= 2334 else 0
        lookahead = int(case.get('copy_only', case['arm'] != 'stock'))
        require((rows, ahead, copies, size, gu, down, group) ==
                (case['rows'], lookahead, count, count * PAYLOAD, fused, fused, lookahead),
                'measured math work or copy engine changed')
        if case['rows'] == SPLIT_ROWS:
            late = count - 1 if case['arm'] == 'final-piece' else 0
            require(values[10:] == ('2', str(late)), 'actual split copy placement differs')
            observed.update(pieces=2, final_piece_copies=late)
        else:
            require(values[10:] == (None, None), 'unexpected split issue metadata')
        wall, setup, retire = map(float, values[7:10])
        warning = root / 'validation.log'
        require(0 < wall < LIMITS['wall'] and 0 <= setup < LIMITS['wall'] and
                0 <= retire < LIMITS['wall'] and
                (traced or wall >= .100) and (not warning.exists() or not warning.read_bytes().strip()) and
                list(file_id(source['path'])) == source['identity'], 'timing budget, model or validation differs')
        if traced:
            check_trace(root, row, err.read_text(), count, bool(lookahead))
        observed.update(host_probe_accepted=True, copies=copies, bytes=size, fused_gu=gu, fused_down=down,
                        wall_s=wall, setup_s=setup, retire_s=retire, copy_group=group)
    except Exception as error:
        observed['error'] = str(error)
    validation.finish(observed, owner, cursor, row['boot'])
    observed['passed'] = bool(observed['passed'] and observed.get('driver_after') == row['driver'])
    print(case['label'], 'passed' if observed['passed'] else observed.get('error', 'Xe fault check failed'), flush=True)
    return observed


def check_trace(root, row, stderr, count, lookahead):
    allowed = bank.previous.read(Path(row['manifest']['path']))
    library = row['probe']['library']
    allowed[str(Path(library['path']).resolve())] = library['sha256']
    loaded = {str(Path(p).resolve()) for p in re.findall(r'^\s*\d+:\s+calling init:\s*(/[^\n]+)$', stderr, re.M)}
    require(all(str(Path(p).resolve()) in loaded for p in row['required']) and
            all(bank.sha(p) == allowed.get(p) for p in loaded), 'actual traced runtime differs')
    trace = (root / 'ur.trace').read_text()
    native_queues = re.findall(r'^\s*<--- urQueueCreateWithNativeHandle\(.*?\.phQueue = 0x[0-9a-f]+ '
                               r'\((0x[0-9a-f]+)\)\) -> UR_RESULT_SUCCESS;', trace, re.M)
    require(len(native_queues) == int(lookahead), 'unexpected native copy queue creation')
    guard_base, = re.findall(r'^\s*<--- urUSMDeviceAlloc\(.*?\.size = ' + str(PAYLOAD + 2 * BANK_GUARD)
                             + r', \.ppMem = 0x[0-9a-f]+ \((0x[0-9a-f]+)\)\) -> UR_RESULT_SUCCESS;',
                             trace, re.M)
    packed = hex(int(guard_base, 16) + BANK_GUARD)
    copies = re.findall(r'^\s*<--- urEnqueueUSMMemcpy\(\.hQueue = (0x[0-9a-f]+), \.blocking = [01],'
                        r' \.pDst = (0x[0-9a-f]+), \.pSrc = (0x[0-9a-f]+), \.size = ' + str(PAYLOAD)
                        + r',.*?\) -> UR_RESULT_SUCCESS;', trace, re.M)
    uploads = [h for h, dst, src in copies if dst == packed and src != packed]
    readbacks = [h for h, dst, src in copies if src == packed and dst != packed]
    compute, = re.findall(r'^\s*<--- urQueueCreate\(.*?\.flags = UR_QUEUE_FLAG_PROFILING_ENABLE\}\), '
                          r'\.phQueue = 0x[0-9a-f]+ \((0x[0-9a-f]+)\)\) -> UR_RESULT_SUCCESS;', trace, re.M)
    measured = native_queues[0] if lookahead else compute
    require(len(copies) == 2 * count + 1 and uploads == [compute] * count + [measured] * count and
            readbacks == [compute],
            'fixture packed uploads or final readback used an unexpected queue')


if __name__ == '__main__':
    arguments = sys.argv[1:]
    split = bool(arguments and arguments[0] == 'split')
    if split:
        KEY, ROOT = SPLIT_KEY, B / SPLIT_KEY.replace('_', '-')
        arguments.pop(0)
    action, = arguments
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', 'build', 'traced', 'clean'),
            'use the pinned Python and one declared campaign stage')
    with (B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        checked.guards.no_model_owners([])
        committed = validation.committed(RESULT)
        revision = (validation.git('rev-parse', 'HEAD').decode().strip() if action == 'prepare' else committed[KEY]['source_commit'])
        planned, parent, overlay, allowed = campaign(revision, split=split)
        if action == 'prepare':
            require(KEY not in committed and not ROOT.exists(), 'fresh experiment only')
            save(dict(planned, stage='prepared', active=False, ownership_closed=True))
        else:
            row = committed[KEY]
            require(not row['active'] and row['ownership_closed'] and all(row[k] == v for k, v in planned.items()),
                    'commit and preserve the exact campaign inputs')
            if action == 'build':
                build(row, parent, overlay, allowed)
            else:
                run(row, action, split=split)
