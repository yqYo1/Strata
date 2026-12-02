"""Build and validate the mode-16 QSA scratch overlay on the retained DFlash2 route."""

from pathlib import Path
import re
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
import dflash2_cold_host_build as build
import dflash2_primary_prefill_speed as speed
import dflash2_primary_retained as reference
from dflash2_decode_ranked_refill_build import BASE, retained_build_inputs
from official_model_sources import merge_delta

bank, require = build.bank, build.require
basis = bank.basis
clock = speed.clock
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
LOGIT_READER = 'tools/sycl/compare_verify_logits.py'
BUILD_KEY = 'dflash2_prefill_qsa_overlay_native_v1'
BUILD_ROOT = bank.B / BUILD_KEY.replace('_', '-')
TWO_PASS_BUILD_KEY = 'dflash2_prefill_mode16_two_pass_native_v1'
TWO_PASS_BUILD_ROOT = bank.B / TWO_PASS_BUILD_KEY.replace('_', '-')
KEY = 'dflash2_prefill_qsa_overlay_check_v1'
VALIDATED_OVERLAY_KEY = 'dflash2_prefill_qsa_overlay_check_v2'
ROOT = bank.B / KEY.replace('_', '-')
LAYER = 'src/prefill/layer_major.inc'
PATCH = 'b3aa3c2c1bf64e89e0f4560a6ea3cf9ac1c2ad45'
BASE_SHA = 'c6883c85b2ff46c7e1f6b6cc2c7872ffb4a89f44bc7e97ebf7c17726dbec7aa7'
PROJECTED_SHA = '5fd0b3ddc175c372db314dc2a10b45d6558cf04f291f742cb93d61027fac534f'
TERMINAL_PATCH = '55fdf6ffc32c03f52a18090ef76a5b7f154707b6'
THREE_PASS_PATCH = '43db01c93face2fe8d50bf92e8d02970a52bfaa4'
THREE_PASS_SHA = '78c9d1573928c721db82ba7636d4ec817a63bb3e09d30003439e9b26983277de'
TERMINAL_SOURCES = {
    'include/strata/program/full_context_diagnostic.hpp': '6ee175be79cb002ffbcb9fb479024e9f2946f8ee8456f0e5068041f9a8b1fa94',
    'src/program/generate.cpp': 'bd5dd93859b7e6dca986d1824893324f70c7f5c62e6dd5555dc63d7abac30bbe',
    'tests/core/full_context_diagnostic_test.cpp': '3f9a3be6f803b0315e165e961589595a053193a6d58b7f6db44bdbc9825bebd3',
}
CONTROLLERS = (*build.CONTROLLERS, 'bench/dflash2_decode_ranked_refill_build.py',
               THIS, LOGIT_READER, 'bench.sh', 'tools/strata_bench.py', speed.physical.THIS,
               speed.checks.THIS, 'data/expert-profile.bin')
SELECTOR = 'STRATA_SYCL_PREFILL_QSA_PREFIX_OVERLAY'
LOGITS = 'STRATA_SYCL_VERIFY_LOGITS'
ORDER = ('separate', 'overlay')
READ, RUNS = speed.READ, 2
ROWS = READ - 1
PREFIX_BYTES = ((ROWS + 3) // 4 * 4) * 2056
PLAN = dict(order=list(ORDER), read=READ, requests_per_process=RUNS,
    scope='Two fresh requests on each of two independent processes on the same built engine. '
          'Change only the QSA scratch owner at the same all-GPU mode16, 32-slot geometry.',
    gates='Require pinned request bodies before submit, the actual allocation charge, complete '
          'FFN and QSA scopes, guard readbacks, unchanged expert and DFlash2 work, and finite '
          'bitwise-equal verifier windows including positions and rejected draft rows.',
    stop='Stop on the first admission, numerical, ownership, validation or device fault failure.',
    limits='Logit capture is a diagnostic. Clean speed, different absolute prefixes, STOP, '
           'two-pass physical context, live RESTORE and sustained decode are separate.')


def with_three_pass_tap(layer):
    # The measured child used a boolean selector. Transplant its callback
    # test at the same branch in the projected enum-based dispatcher.
    old = b'        !on_stage_chunk && !on_layer && !command_profile_on && !profile_requested) {\n'
    typed = (b'        !on_stage_chunk && (!on_layer || on_layer.target<Dflash2PrefillTaps::LayerTap>()) &&\n'
             b'        !command_profile_on && !profile_requested) {\n')
    note = (b"    // The DFlash2 tap stores each layer's contribution by absolute token\n"
            b'    // position. Its owner and tail range span all recursive sweeps.\n')
    before, after = (basis.validation.git('show', rev + ':' + LAYER)
                     for rev in (THREE_PASS_PATCH + '^', THREE_PASS_PATCH))
    require(before.count(old) == layer.count(old) == 1 and after.count(note) == 1
            and before.replace(old, typed) == after.replace(note, b''), 'the original three-pass callback changed')
    result = layer.replace(old, typed)
    require(result.count(typed) == 1 and result.replace(typed, old) == layer
            and bank.stage.hashed({LAYER: result})[LAYER] == THREE_PASS_SHA,
            'the three-pass callback delta differs or does not reverse')
    return result


def two_pass_sources(payload):
    from prefill_sweep_check import MODE16_BASE, MODE16_CHANGES, MODE16_EXPECTED, project_mode16_source

    require(MODE16_BASE == BASE and MODE16_CHANGES[0] == PATCH, 'the two-pass parent changed')
    changed = {name: project_mode16_source(name, payload[name]) for name in MODE16_EXPECTED}
    changed[LAYER] = with_three_pass_tap(changed[LAYER])
    for name, digest in TERMINAL_SOURCES.items():
        before = payload[name]
        after = merge_delta(before, name, TERMINAL_PATCH + '^', TERMINAL_PATCH)
        require(bank.stage.hashed({name: after})[name] == digest
                and merge_delta(after, name, TERMINAL_PATCH, TERMINAL_PATCH + '^') == before,
                'the terminal diagnostic delta differs: ' + name)
        changed[name] = after
    return changed, (*MODE16_CHANGES, THREE_PASS_PATCH, TERMINAL_PATCH)


def overlay_evidence():
    model = basis.validation.committed(bank.RESULT, (VALIDATED_OVERLAY_KEY,))
    native = basis.validation.committed(bank.RESULT, (BUILD_KEY,))
    require(reference.closed(model, 'closed') and reference.closed(native, 'built')
            and native['native_base_commit'] == BASE and native['native_source_commit'] == PATCH
            and model['native_source_commit'] == PATCH and model['binary'] == native['binaries']['strata']
            and model['native_build_sha256'] == bank.signature(native)
            and model['decision']['equal_target_logits']
            and model['decision']['same_work'] and model['decision']['independent_processes'] == 2,
            'finish the same-build overlay comparison first')
    control, overlay = model['processes']
    require((control['arm'], overlay['arm']) == ORDER
            and all(p['ownership_closed'] and not p['fresh_faults']
                    and p['native_exit_code'] == 0 and p['request_routes_checked_before_continue'] == RUNS
                    for p in (control, overlay)),
            'require both closed same-build target captures')
    comparison = overlay['logit_comparison']
    require(comparison['bitwise_equal'] and comparison['absolute_error_max'] == 0.0
            and comparison['windows'] == control['logits_windows'] == overlay['logits_windows'] >= RUNS
            and comparison['top1_matches'] == comparison['rows'] == control['logits_rows'] == overlay['logits_rows'],
            'require the complete target logit comparison')
    return bank.signature(model)


def build_inputs(revision, two_pass=False, *, historical_controls=False):
    donor, base, original, payload, controls = retained_build_inputs(
        revision, CONTROLLERS, historical_controls=historical_controls)
    require(base['native_source_commit'] == BASE and base['source_files'][LAYER] == BASE_SHA,
            'recover the exact retained mode16 build')
    if two_pass:
        evidence = dict(overlay_validation_sha256=overlay_evidence())
        projected, patches = two_pass_sources(payload)
    else:
        before = payload[LAYER]
        after = merge_delta(before, LAYER, PATCH + '^', PATCH)
        require(bank.stage.hashed({LAYER: after})[LAYER] == PROJECTED_SHA
                and merge_delta(after, LAYER, PATCH, PATCH + '^') == before,
                'recover the exact reversible QSA storage change')
        projected, patches, evidence = {LAYER: after}, (PATCH,), {}
    changed = bank.stage.hashed(projected)
    payload.update(projected)
    files = bank.stage.hashed(payload)
    require(files == (base['source_files'] | changed), 'another native input changed')
    recipe = base['recipe']
    root = TWO_PASS_BUILD_ROOT if two_pass else BUILD_ROOT
    prior, current = str(build.primary.ROOT), str(root)
    configure = [arg.replace(prior, current) for arg in recipe['configure']]
    require(configure[2:5] == [str(root / 'source'), '-B', str(root / 'build')]
            and recipe['targets'] == build.primary.TARGETS,
            'relocate only the retained build paths')
    fields = dict(source_commit=revision, native_base_commit=base['native_source_commit'],
                  native_source_commit=patches[-1], overlay_commit=patches[-1], source_files=files,
                  overlays=changed, controller_sources=controls,
                  base_binary=donor['binary'], base_build_sha256=donor['native_build_sha256'],
                  foundation=base['foundation'], external_inputs=base['external_inputs'],
                  build_tools=base['build_tools'], driver=donor['driver'],
                  native_validation_probe=donor['native_validation_probe'],
                  recipe=dict(configure=configure, targets=recipe['targets'],
                              environment={k: v.replace(prior, current) for k, v in recipe['environment'].items()}),
                  **evidence)
    if two_pass:
        fields['native_deltas'] = list(patches)
    return fields, payload, original, base


def build_context(two_pass=False):
    ctx = basis.core.source.device.load_module('qsa_overlay_native_build', build.__file__)
    key, root = (TWO_PASS_BUILD_KEY, TWO_PASS_BUILD_ROOT) if two_pass else (BUILD_KEY, BUILD_ROOT)
    tree = root / 'source'
    names = (LAYER,)
    if two_pass:
        from prefill_sweep_check import MODE16_EXPECTED, TEST
        # The host planner source is retained for recovery. It is built by
        # the separate host check and is outside this engine link.
        names = tuple(n for n in (*MODE16_EXPECTED, *TERMINAL_SOURCES) if n != TEST)
    ctx.KEY, ctx.ROOT, ctx.TREE, ctx.OVERLAYS = key, root, tree, names
    ctx.inputs = lambda revision: build_inputs(revision, two_pass)

    def prepare():
        require(not root.exists() and key not in basis.validation.committed(bank.RESULT),
                'inspect the prior mode16 candidate build')
        previous = BUILD_ROOT if two_pass else TWO_PASS_BUILD_ROOT
        other_roots = (previous, bank.B / 'dflash2-prefill-sweep-native-v1',
                       bank.B / 'dflash2-prefill-full-bank-source-native-v1')
        require(not any((old / 'build').exists() for old in other_roots),
            'retire the completed comparison build before creating another generation')
        revision = basis.validation.git('rev-parse', 'HEAD').decode().strip()
        row, payload, _, _ = ctx.inputs(revision)
        root.mkdir(mode=0o700)
        for name in ('owned', 'tmp', 'cache'):
            (root / name).mkdir(mode=0o700)
        for name, raw in payload.items():
            target = tree / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        scope = ('Mode16 two-pass schedule and DFlash2 terminal diagnostic' if two_pass else PLAN['scope'])
        row.update(stage='prepared', commands=[], active=False, passed=False, complete=False,
                   ownership_closed=True, scope=scope,
                   retention='Retain through the planned mode16 qualification; review at closure.')
        ctx.check(row, committed=False)
        ctx.save(row)

    ctx.prepare = prepare
    return ctx


def baseline():
    row = reference.baseline()
    native = bank.previous.read(BUILD_ROOT / 'record.json')
    require(reference.closed(native, 'built')
            and native['base_binary'] == row['binary'] and native['base_build_sha256'] == row['native_build_sha256']
            and native['native_source_commit'] == PATCH
            and native['native_validation_probe'] == row['native_validation_probe'],
            'require the checked overlay engine built from the qualified reference')
    build_context().check(native)
    measured = bank.previous.historic(reference.TIMING, speed.KEY)
    hashes = measured['request_hashes'][str(READ)][:RUNS]
    require(len(hashes) == len(set(hashes)) == RUNS, 'require the two original input hashes')
    return dict(row, binary=native['binaries']['strata'], native_source_commit=PATCH,
                native_build_sha256=bank.signature(build.builder.compact(native)),
                request_hashes={str(READ): hashes})


def logits_path(plan):
    return Path(plan['root']) / 'verify-logits.f32'


def environment(row, plan):
    env = speed.environment(row, dict(plan, arm='retain'))
    require(not any(k in env for k in (SELECTOR, LOGITS, 'STRATA_TRACE')),
            'unexpected inherited overlay or logit capture setting')
    return dict(env, **{SELECTOR: str(int(plan['arm'] == 'overlay')), LOGITS: str(logits_path(plan))})


def command(plan):
    argv = speed.command(plan)
    argv[argv.index('--runs') + 1] = str(RUNS)
    return argv


def qsa_prefix_bytes(text):
    prefix = 'strata prefill: QSA BF16 operands, FP32 online state/accumulation; '
    lines = [line[len(prefix):] for line in text.splitlines() if line.startswith(prefix)]
    require(len(lines) == 1, 'expected one QSA prefix receipt')
    match = re.fullmatch(r'KV=active-logical-prefix transient_bytes=([1-9]\d*); .+', lines[0])
    require(match is not None, 'wrong QSA prefix mode or extent')
    return int(match[1])


def mode16_workspace(rows):
    layout = speed.workspace.workspace(rows, split=True, relocated=True)
    fixed_bytes = rows * 20480 + speed.SLOTS * speed.workspace.STRIDE + layout['extra'] + 256 + (512 << 20)
    return dict(layout, fixed_bytes=fixed_bytes)


def route(text, plan):
    observed = speed.route(text, dict(plan, arm='retain'))
    active = plan['arm'] == 'overlay'
    marker = re.findall(r'^strata prefill QSA prefix overlay: active=(\d) shared_bytes=(\d+)$', text, re.M)
    require(marker == ([('1', str(PREFIX_BYTES))] if active else []), 'QSA overlay admission differs')
    one = speed.workspace.one
    split = one(text, 'strata MoE split admission: ')
    admission = one(text, 'strata MoE accumulator admission: ')
    layout = mode16_workspace(ROWS)
    fixed = int(admission['fixed_including_headroom_bytes'])
    require(qsa_prefix_bytes(text) == PREFIX_BYTES
            and int(split['tail_payload_bytes']) == layout['tail_payload'] >= PREFIX_BYTES
            and int(split['extra_allocation_bytes']) == layout['extra']
            and fixed == layout['fixed_bytes'] + (0 if active else PREFIX_BYTES),
            'QSA or accumulator byte accounting changed')
    memory = dict(shared_bytes=PREFIX_BYTES if active else 0, planned_bytes=fixed,
                  available_bytes=int(admission['free_gpu_bytes']))
    return dict(observed, memory=memory)


def observe_input(outcome, root, request, expected):
    logs = list((Path(root) / 'bench').glob('*/requests.jsonl'))
    require(len(logs) == 1, 'need the owned request journal before dispatch')
    journal = basis.comparison.shared.client.verify_request_journal(logs[0].parent)
    pending = journal['pending']
    require(journal['valid'] and not journal['complete'] and not journal['failed_gates']
            and len(pending) == 1 and journal['pending_gates'] == pending, 'invalid request gate')
    record, = pending
    require((record['phase'], record['run'], record['turn'], record['request_sha256'])
            == ('prefill-only', request, None, expected), 'live input differs from the pinned request')
    outcome['request_bodies_checked_before_submit'] = request + 1


def check_logits(outcome, row, plan):
    from compare_verify_logits import compare, read

    path = logits_path(plan)
    require(0 < path.stat().st_size <= row['budgets']['file_cap'], 'missing or oversized verifier windows')
    windows = read(path)
    require([p for p, _, _ in windows].count(ROWS) == RUNS
            and windows[0][0] == ROWS and all(p >= ROWS for p, _, _ in windows),
            'logits do not include both first target windows')
    outcome.update(logits_sha256=bank.sha(path), logits_windows=len(windows),
                   logits_rows=sum(len(tokens) for _, tokens, _ in windows))
    if row['processes']:
        control = logits_path(row['plans'][0])
        require(bank.sha(control) == row['processes'][0]['logits_sha256'], 'baseline logit capture changed')
        result = compare(read(control), windows)
        outcome['logit_comparison'] = {k: result[k] for k in (
            'windows', 'rows', 'bitwise_equal', 'top1_matches', 'absolute_error_max')}
        require(result['bitwise_equal'], 'overlay changed the target verifier windows')


def experiment():
    ctx = clock.experiment()
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.baseline, ctx.protocol, ctx.command, ctx.environment = baseline, PLAN, command, environment
    ctx.configuration = speed.generation.configuration
    ctx.budgets = dict(ctx.budgets, wall=1000, file_cap=128 << 20, total_cap=192 << 20)
    original_current, original_save = ctx.current, ctx.save
    speed_pins = speed.experiment().pins

    def pins(revision):
        values = speed_pins(revision)
        for name in (THIS, LOGIT_READER):
            source = bank.P / name
            require(source.read_bytes() == basis.validation.git('show', revision + ':' + name),
                    'changed overlay diagnostic input: ' + name)
            values[name] = bank.sha(source)
        return values

    def save(row):
        if row['stage'] == 'prepared':
            for plan in row['plans']:
                plan.update(read=READ, heads=speed.HEADS)
        original_save(row)

    def current(row):
        require(all((p['read'], p['heads']) == (READ, speed.HEADS) for p in row['plans']),
                'frozen prefill input extent changed')
        normalized = [{k: v.replace(p['root'], '<process>') for k, v in environment(row, p).items()
                       if k != SELECTOR} for p in row['plans']]
        require(all(e == normalized[0] for e in normalized), 'another native setting changes between arms')
        return original_current(row)

    def run(index):
        row = bank.previous.read(ROOT / 'record.json')
        plan = row['plans'][index]
        require(not logits_path(plan).exists(), 'inspect the prior logit capture')
        runner = basis.core.source.device.load_module('qsa_overlay_diagnostic', basis.comparison.__file__)
        original_models = runner.shared.models
        runner.shared = SimpleNamespace(**vars(runner.shared))
        runner.fingerprint = bank.signature

        def model_pins(config, assets, full=False):
            original_models.model_pins(row['configuration'], assets, full=full)
            for flag in ('--draft-model', '--mtp-draft-vocab'):
                path = config['args'][config['args'].index(flag) + 1]
                require(bank.sha(path) == row['dflash2_assets'][path], 'actual DFlash2 asset changed')

        def gate(outcome, request, stage, _raw):
            if stage == 'begin':
                observe_input(outcome, plan['root'], request, row['request_hashes'][str(READ)][request])

        def validate_model(text, _plan):
            require(text.count('strata native head DPAS: ready=1 columns=4 layout=canonical') == 1
                    and not re.search(r'(?m)^strata mtp: .*loaded|strata loan audit:|strata DFlash2 tap payload:', text),
                    'unexpected head, MTP layer or additional observer')

        def after_execution(outcome, data, selected):
            require(outcome['request_bodies_checked_before_submit'] == RUNS
                    and outcome['request_routes_checked_before_continue'] == RUNS, 'a request skipped qualification')
            for route, sample in zip(outcome['routes'], outcome['samples'], strict=True):
                require(route['native_request'] == [READ, 0, READ, 24,
                        sample['drafts_accepted'], sample['drafts_offered']], 'native and client work differ')
            if data['processes']:
                for ref, observed in zip(data['processes'][0]['routes'], outcome['routes'], strict=True):
                    require({k: v for k, v in observed.items() if k != 'memory'} ==
                            {k: v for k, v in ref.items() if k != 'memory'}, 'prefill or DFlash2 work changed')
            outcome['arm'] = selected['arm']
            check_logits(outcome, data, selected)

        def decision(processes):
            require(tuple(p['arm'] for p in processes) == ORDER and all(p['passed'] for p in processes)
                    and processes[1]['logit_comparison']['bitwise_equal'], 'require both diagnostic arms')
            return dict(same_work=True, independent_processes=2, equal_target_logits=True,
                        speed_eligible=False, adopted=False)

        runner.shared.models = SimpleNamespace(model_pins=model_pins)
        policy = SimpleNamespace(ROOT=ROOT, ORDER=[(READ, speed.HEADS)] * len(ORDER), RUNS=RUNS,
            current=current, native_context=lambda data, _plan: data, environment=environment, save=save,
            request_route=route, observe_gate=gate, validate_model_text=validate_model,
            observe_lifetime=lambda outcome, _stage, _raw: outcome.update(clean_speed=False),
            after_execution=after_execution, decision=decision)
        runner.run(index, policy)

    ctx.pins, ctx.current, ctx.save, ctx.run = pins, current, save, run
    return ctx


if __name__ == '__main__':
    require(sys.executable == basis.reference.model.PYTHON and len(sys.argv) == 2,
            'use the pinned Python and select one build or model stage')
    action = sys.argv[1]
    if action in ('build-prepare', 'build-configure', 'build-compile'):
        build_context().main(action.removeprefix('build-'))
    elif action in ('build-two-prepare', 'build-two-configure', 'build-two-compile'):
        build_context(two_pass=True).main(action.removeprefix('build-two-'))
    else:
        clock.main(experiment())
