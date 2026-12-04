"""Build retained prefill engines with a request-scoped decode placement overlay."""

import fcntl
import json
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
import dflash2_prefill_ple_record_window as grouped
import dflash2_decode_layer_quota_replay as quota
from make_profile import write_profile

bank, early, require = grouped.bank, grouped.early, grouped.require
validate = grouped.validate
builder, source = early.builder, early.source
load = bank.basis.core.source.device.load_module
THIS = 'bench/dflash2_decode_layer_placement_build.py'
KEY = 'dflash2_decode_layer_placement_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
TREE = ROOT / 'source'
PREIMAGE = 'be65a4811e953e3299dea61e802d09c59071f025'
NATIVE_BASE = '968e71988953dca3d98037d3b3fec9f903bdfd6f'
CANDIDATE = '398d6480ba395ec9cfb1eede5daa1303ea974470'
GENERATOR = 'src/program/generate.cpp'
BUDGET_KEY = 'dflash2_decode_placement_budget_native_v1'
BUDGET_ROOT = bank.B / BUDGET_KEY.replace('_', '-')
BUDGET_PROFILES_KEY = 'dflash2_decode_placement_budget_profiles_v1'
BUDGET_PROFILES_ROOT = bank.B / BUDGET_PROFILES_KEY.replace('_', '-')
QUERY_BUILD = 'bench/dflash2_decode_query_drafter_build.py'
ADMISSION = 'bench/dflash2_decode_layer_placement_check.py'
PROFILES_FILE = 'data/expert-profile.bin'
PROFILE_SLOTS = 'tests/data/dflash2_decode_layer_placement_slots.json'
EXPERT_LAYOUT = 'tests/data/native_experts/iq3_s.txt'
PRIOR_TIMING = 'ac3638fb3708cccaa6e73bc8629cb048af148e7d'
PRIOR_PLACEMENT = 'dflash2_decode_phase_placement_speed_v1'


def object_paths(row, root):
    directory = root / 'build'
    return sorted(Path(path).relative_to(directory).as_posix()
                  for path in row['actual_inputs']['objects'])


def placement_rankings():
    profile = bank.P / PROFILES_FILE
    formats = quota.replay.manifest_formats(bank.P / EXPERT_LAYOUT)
    order, stock, sizes, _ = quota.stock_geometry(profile, quota.replay.expected_membership(profile), formats)
    selections = json.loads((bank.P / PROFILE_SLOTS).read_bytes())
    require(isinstance(selections, list) and len(selections) == quota.replay.LAYERS
            and all(isinstance(layer, list) for layer in selections)
            and all(type(expert) is int and 0 <= expert < quota.replay.EXPERTS
                    for layer in selections for expert in layer), 'invalid committed placement slots')
    blend = [(layer, expert) for layer, experts in enumerate(selections) for expert in experts]
    require(len(blend) == len(stock) == len(set(blend)) and blend[:quota.PROTECTED] == stock[:quota.PROTECTED]
            and [layer for layer, _ in blend] == [layer for layer, _ in stock],
            'the blend must keep the protected slots and per-layer capacities')
    rankings = {}
    for name, slots in (('stock', stock), ('blend', blend)):
        ranking, capacity = quota.global_profile(slots, order, sizes)
        require(capacity == 968, 'the recovered profile changed its original byte budget')
        rankings[name] = ranking
    return rankings


def prepare_budget_profiles():
    """Materialize only the slot order already qualified on both holdouts."""
    import dflash2_decode_placement_budget_capture as capture

    budget = capture.budget
    holdout = validate.committed(bank.RESULT, (capture.KEY,))
    require(grouped.wait.retained.closed(holdout, 'closed')
            and holdout['decision']['advance_to_native_placement']
            and [p['arm'] for p in holdout['processes']] == list(capture.capture.ORDER)
            and all(p['passed'] and p['ownership_closed'] and not p['fresh_faults'] for p in holdout['processes']),
            'both independent stock captures must qualify the frozen map')
    revision = source.git(bank.P, 'rev-parse', 'HEAD').decode().strip()
    inputs = (*budget.INPUTS, THIS, capture.THIS, capture.capture.THIS)
    controls = source.pin(bank.P, inputs)['source_sha256']
    require(set(controls) == set(inputs)
            and bank.stage.hashed(dict(source.blobs(bank.P, revision, controls))) == controls,
            'commit the exact profile and qualification readers')

    stock_masks, candidate_masks, formats, selected_digest, _ = capture.placement()
    require(selected_digest == holdout['frozen_rank_sha256'], 'holdout selected a different map')
    order, stock, sizes, slot_bytes = quota.stock_geometry(bank.P / PROFILES_FILE, stock_masks, formats)
    trained = budget.historic(budget.TRAINED, budget.TRAINED_KEY)
    full = budget.measured_rankings(order, stock, sizes, trained['candidates'][3]['ranking_sha256'])
    selected = [new if candidate_masks[new[0]] >> new[1] & 1 else old
                for old, new in zip(stock, full, strict=True)]
    changed = [i for i, (old, new) in enumerate(zip(stock, selected, strict=True)) if old != new]
    expected = validate.committed(bank.RESULT, (budget.KEY,))
    chosen = expected['candidates'][expected['selected_candidate_index']]
    require(selected[:quota.PROTECTED] == stock[:quota.PROTECTED] and quota.masks(selected) == candidate_masks
            and [p[0] for p in selected] == [p[0] for p in stock] and len(changed) == chosen['changed_slots']
            and 2 * sum(slot_bytes[i] for i in changed) == chosen['requested_roundtrip_bytes'],
            'recovered slots must preserve the protected prefix, layers and copy budget')

    target = BUDGET_PROFILES_ROOT
    require(not target.exists(), 'inspect existing materialized profiles before retrying')
    with tempfile.TemporaryDirectory(prefix='placement-profiles-', dir=bank.B) as temp:
        staged = Path(temp) / 'profiles'
        staged.mkdir(mode=0o700)
        files = {}
        for name, slots in (('stock', stock), ('half-budget', selected)):
            ranked, requested = quota.global_profile(slots, order, sizes)
            rank_digest = quota.rank_sha256(ranked)
            require(requested == 968 and (name == 'stock' or rank_digest == selected_digest),
                    'materialized rank or packed cache capacity changed')
            file = staged / (name + '.bin')
            write_profile(file, ranked)
            require(quota.read_profile(file) == ranked, 'profile readback changed the rank order')
            files[name] = dict(path=str(target / file.name), bytes=file.stat().st_size,
                               sha256=bank.sha(file), rank_sha256=rank_digest)
        receipt = dict(source_commit=revision, controller_sources=controls, holdout_sha256=bank.signature(holdout),
                       stock_slots=len(stock), protected_slots=quota.PROTECTED, changed_slots=len(changed),
                       requested_roundtrip_bytes=chosen['requested_roundtrip_bytes'], profiles=files,
                       model_executed=False)
        (staged / 'record.json').write_text(json.dumps(receipt, indent=2) + '\n')
        staged.rename(target)
    print(json.dumps(receipt, indent=2))


def budget_profiles():
    import dflash2_decode_placement_budget_capture as capture

    receipt_path = BUDGET_PROFILES_ROOT / 'record.json'
    receipt = bank.previous.read(receipt_path)
    committed = validate.committed(bank.RESULT, (BUDGET_PROFILES_KEY,))
    holdout = validate.committed(bank.RESULT, (capture.KEY,))
    require(committed == dict(receipt, receipt_sha256=bank.sha(receipt_path))
            and receipt['holdout_sha256'] == bank.signature(holdout)
            and holdout['decision']['advance_to_native_placement'] and not receipt['model_executed'],
            'require the materialized profiles and their original stock holdout')
    profiles = receipt['profiles']
    require(set(profiles) == {'stock', 'half-budget'}
            and all(p['path'] == str(BUDGET_PROFILES_ROOT / (name + '.bin'))
                    and Path(p['path']).stat().st_size == p['bytes'] and bank.sha(p['path']) == p['sha256']
                    for name, p in profiles.items()), 'the budget profile files changed')
    require(profiles['half-budget']['rank_sha256'] == holdout['frozen_rank_sha256'],
            'the installed profile must be the preselected budget candidate')
    return committed


def budget_context():
    ctx = load('decode_budget_native_build', bank.P / QUERY_BUILD)
    ctx.KEY, ctx.ROOT, ctx.TREE = BUDGET_KEY, BUDGET_ROOT, BUDGET_ROOT / 'source'
    ctx.TARGETS = list(ctx.primary.TARGETS)
    ctx.CONTROLLERS = (*ctx.CONTROLLERS, THIS, ADMISSION, PROFILES_FILE, EXPERT_LAYOUT)

    def inputs(revision, *, historical=False):
        fields, payload, original = ctx.retained_inputs(revision, historical=historical)
        overlay = dict(source.blobs(bank.P, CANDIDATE, (GENERATOR,)))
        expected = dict(source.blobs(bank.P, NATIVE_BASE, (GENERATOR,)))
        require(payload[GENERATOR] == expected[GENERATOR] != overlay[GENERATOR]
                and fields['controller_sources']['LICENSE'] == ctx.LICENSE_HASH,
                'project only the owned placement generator onto the selected primary source')
        materialized = budget_profiles()
        payload.update(overlay)
        fields.update(native_source_commit=CANDIDATE, overlays=bank.stage.hashed(overlay),
                      source_files=bank.stage.hashed(payload), profiles=materialized['profiles'],
                      profile_proof_sha256=bank.signature(materialized))
        return fields, payload, original

    ctx.inputs = inputs
    return ctx


def build_inputs(revision):
    archived = bank.previous.read(grouped.BUILD_ROOT / 'record.json')
    checked = validate.committed(bank.RESULT, (grouped.BUILD_KEY,))
    require(grouped.wait.retained.closed(archived, 'built') and builder.compact(archived) == checked
            and archived['native_source_commit'] == PREIMAGE
            and archived['native_base_commit'] == NATIVE_BASE
            and archived['overlay_commit'] == PREIMAGE, 'require the live measured whole-window build')
    foundation = grouped.build_context().check(archived)
    fields, payload, _, _ = grouped.build_inputs(PREIMAGE)
    source_hashes = archived['source_files']
    require(fields['source_files'] == bank.stage.hashed(payload) == source_hashes,
            'recover the original source projection from Git')
    preimage = dict(source.blobs(bank.P, NATIVE_BASE, (GENERATOR,)))
    overlay = dict(source.blobs(bank.P, CANDIDATE, (GENERATOR,)))
    native_compiled = archived['actual_inputs']['compiled']
    measured_path = str(grouped.TREE / GENERATOR)
    require(preimage[GENERATOR] == payload[GENERATOR] != overlay[GENERATOR]
            and native_compiled[measured_path] == source_hashes[GENERATOR],
            'replace only the generator actually compiled in the measured build')
    payload.update(overlay)
    projected = bank.stage.hashed(payload)
    require(projected.keys() == source_hashes.keys()
            and {p for p, h in projected.items() if h != source_hashes[p]} == {GENERATOR},
            'the candidate may change only the measured generator')

    paths = (*archived['controller_sources'], THIS, PROFILES_FILE, PROFILE_SLOTS, EXPERT_LAYOUT,
             quota.THIS, 'bench/dflash2_decode_residency_replay.py',
             'tools/make_profile.py', 'tools/sycl/cpu_work_census.py',
             'bench/dflash2_decode_layer_placement_check.py',
             'bench/dflash2_decode_layer_placement_speed.py',
             'bench/dflash2_prefill_ple_horizon_continuation.py')
    controls = source.pin(bank.P, paths)['source_sha256']
    require(controls.keys() == set(paths)
            and bank.stage.hashed(dict(source.blobs(bank.P, revision, controls))) == controls,
            'commit the exact build controller, profiles and inherited helpers')
    timing = bank.previous.historic(PRIOR_TIMING, PRIOR_PLACEMENT)
    prior_profiles = timing['qualified_profiles']
    require(grouped.wait.retained.closed(timing, 'closed') and set(prior_profiles) == {'stock', 'blend'}
            and len(timing['processes']) == 6
            and not timing['decision']['eligible_for_qualification']
            and all(s['tg_wins'] == 3 and s['tg_geomean'] > 1 for s in timing['decision']['summary'].values()),
            'require the owned placement evidence and original profile identities')
    profiles = {name: dict(asset, path=str(ROOT / 'profiles' / (name + '.bin')))
                for name, asset in prior_profiles.items()}

    old_root, new_root = str(grouped.BUILD_ROOT), str(ROOT)
    recipe = archived['recipe']
    configure = [arg.replace(old_root, new_root) for arg in recipe['configure']]
    require(configure[2:5] == [str(TREE), '-B', str(ROOT / 'build')]
            and recipe['targets'] == early.base_build.primary.TARGETS,
            'relocate only the measured compiler and build paths')
    fields = {key: archived[key] for key in ('native_base_commit', 'foundation', 'external_inputs',
              'build_tools', 'driver', 'base_binary', 'base_build_sha256')}
    fields.update(source_commit=revision, native_source_commit=CANDIDATE, overlay_commit=CANDIDATE,
                  overlays=bank.stage.hashed(overlay), source_files=projected, controller_sources=controls,
                  prefill_build_sha256=bank.signature(checked), prior_placement_sha256=bank.signature(timing),
                  profiles=profiles, object_paths_sha256=bank.signature(object_paths(archived, grouped.BUILD_ROOT)),
                  recipe=dict(configure=configure, targets=recipe['targets'],
                              environment={k: v.replace(old_root, new_root) for k, v in recipe['environment'].items()}))
    return fields, payload, foundation, archived


def context():
    ctx = load('decode_layer_placement_build', early.base_build.__file__)
    ctx.KEY, ctx.ROOT, ctx.TREE, ctx.OVERLAYS = KEY, ROOT, TREE, (GENERATOR,)
    ctx.inputs = build_inputs
    check = ctx.check

    def checked(row, committed=True):
        foundation = check(row, committed=committed)
        require(all(bank.sha(profile['path']) == profile['sha256'] for profile in row['profiles'].values()),
                'a generated expert profile differs from the original comparison')
        if row['stage'] == 'built':
            require(bank.signature(object_paths(row, ROOT)) == row['object_paths_sha256'],
                    'require the complete measured translation-unit set')
        return foundation

    def prepare():
        require(not ROOT.exists() and KEY not in validate.committed(bank.RESULT),
                'inspect the existing placement generation before preparing')
        revision = source.git(bank.P, 'rev-parse', 'HEAD').decode().strip()
        fields, payload, _, _ = build_inputs(revision)
        ROOT.mkdir(mode=0o700)
        for name in ('owned', 'tmp', 'cache', 'profiles'):
            (ROOT / name).mkdir(mode=0o700)
        for name, ranking in placement_rankings().items():
            write_profile(fields['profiles'][name]['path'], ranking)
        for name, contents in payload.items():
            target = TREE / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(contents)
        row = dict(fields, stage='prepared', active=False, commands=[], complete=False, passed=False,
                   ownership_closed=True, scope='Same prefill and decode by default. An opt-in decode placement '
                   'change uses the existing per-layer stock cache.',
                   retention='Keep for the named model admission, cancellation and paired placement timings.')
        checked(row, committed=False)
        ctx.save(row)

    ctx.check, ctx.prepare = checked, prepare
    return ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON, 'use the pinned build controller interpreter')
    if action.startswith('budget-'):
        with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            builder.guards.no_model_owners([])
            stage = action.removeprefix('budget-')
            if stage == 'profiles':
                prepare_budget_profiles()
            else:
                require(stage in ('prepare', 'configure', 'compile'), 'choose a budget build stage')
                ctx = budget_context()
                require(not (bank.B / 'dflash2-decode-query-drafter-native-v3/build').exists(),
                        'complete the exact-source review and retire the preceding candidate first')
                ctx.builder.ROOT, ctx.builder.KEY, ctx.builder.TARGETS = ctx.ROOT, ctx.KEY, ctx.TARGETS
                ctx.builder.check, ctx.builder.save = ctx.check, ctx.save
                if stage == 'prepare':
                    ctx.prepare('Unchanged prefill with opt-in decode placement from the two stock holdouts.',
                                'Third generation through switch, STOP, failure and paired long-input checks. '
                                'Revisit at the first failed gate or matched comparison closure.')
                else:
                    ctx.builder.execute(stage)
    else:
        context().main(action)
