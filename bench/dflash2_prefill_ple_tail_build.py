"""Rebuild the entire measured PLE engine with a bounded prefill read lookahead."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_ple_record_window as grouped

bank, wait, require = grouped.bank, grouped.wait, grouped.require
validate, early = grouped.validate, grouped.early
load = bank.basis.core.source.device.load_module
THIS = str(Path(__file__).resolve().relative_to(bank.P))
COMPARE = 'bench/dflash2_prefill_ple_tail_compare.py'
KEY = 'dflash2_prefill_ple_tail_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
TREE = ROOT / 'source'
HOST_KEY = 'dflash2_prefill_ple_tail_host_v1'
HOST_ROOT = ROOT / 'host-fixture'
PREIMAGE = 'be65a4811e953e3299dea61e802d09c59071f025'
CHANGED_TUS = ('src/ngram/ple_reader.cpp',)
CHANGED_INPUTS = (*CHANGED_TUS, 'include/strata/ngram/prefill_record_reader.hpp', grouped.READER)


def object_paths(build, directory):
    return sorted(Path(name).relative_to(directory / 'build').as_posix()
                  for name in build['actual_inputs']['objects'])


def source_projection(revision, baseline, source_files):
    require(bank.stage.hashed(baseline) == source_files
            and set(CHANGED_INPUTS) <= source_files.keys(), 'recover the recorded PLE source projection')
    changed = early.source.git(bank.P, 'diff', '--no-renames', '--name-only',
                               PREIMAGE, revision).decode().splitlines()
    # The candidate build receives the archived inputs with the reader overlay.
    changed_projection = set(changed).intersection(source_files)
    preimages = dict(early.source.blobs(bank.P, PREIMAGE, CHANGED_INPUTS))
    candidate = dict(early.source.blobs(bank.P, revision, CHANGED_INPUTS))
    require(changed_projection == set(preimages) == set(candidate) == set(CHANGED_INPUTS)
            and all(preimages[path] == baseline[path] and candidate[path] != preimages[path]
                    for path in CHANGED_INPUTS),
            'change only the three committed reader and host fixture inputs')
    return baseline | candidate, source_files | bank.stage.hashed(candidate)


def relocate_recipe(recipe):
    old_root, new_root = str(grouped.BUILD_ROOT), str(ROOT)
    configure = [arg.replace(old_root, new_root) for arg in recipe['configure']]
    require(recipe['targets'] == early.base_build.primary.TARGETS
            and configure[2:5] == [str(TREE), '-B', str(ROOT / 'build')],
            'relocate only the original source, build and private cache paths')
    environment = {k: v.replace(old_root, new_root) for k, v in recipe['environment'].items()}
    return dict(configure=configure, targets=recipe['targets'], environment=environment)


def build_inputs(revision):
    archived = bank.previous.read(grouped.BUILD_ROOT / 'record.json')
    retained = validate.committed(bank.RESULT, (grouped.BUILD_KEY,))
    reference = validate.committed(bank.RESULT, ('dflash2_prefill_ple_horizon_cache_v1',))
    digest = bank.signature(retained)
    require(wait.retained.closed(archived, 'built') and early.builder.compact(archived) == retained
            and archived['source_commit'] == archived['native_source_commit'] == PREIMAGE
            and wait.retained.closed(reference, 'closed')
            and reference['native_source_commit'] == PREIMAGE
            and reference['native_build_sha256'] == digest
            and reference['binary'] == archived['binaries']['strata']
            and reference['decision']['warm_cache_advances'],
            'recover the exact measured whole-window PLE baseline')
    original_context = grouped.build_context()
    baseline = original_context.inputs(PREIMAGE)

    def checked_baseline(revision):
        require(revision == PREIMAGE, 'the retained build must use the checked source projection')
        return baseline

    original_context.inputs = checked_baseline
    original = original_context.check(archived)
    old_source = archived['source_files']
    fields, baseline_payload, _, _ = baseline
    require(fields['source_files'] == old_source, 'retained build projection changed')
    payload, source_hashes = source_projection(revision, baseline_payload, old_source)

    controller_paths = (*archived['controller_sources'], THIS, COMPARE)
    controls = early.source.pin(bank.P, controller_paths)['source_sha256']
    require(set(controls) == set(controller_paths)
            and bank.stage.hashed(dict(early.source.blobs(bank.P, revision, controls))) == controls,
            'commit the actual build and timing helpers before materializing the candidate')

    prior_fields = ('native_base_commit', 'foundation', 'external_inputs', 'build_tools',
                    'driver', 'base_binary', 'base_build_sha256')
    fields = {key: archived[key] for key in prior_fields}
    fields.update(
        source_commit=revision, native_source_commit=revision, overlay_commit=revision,
        source_files=source_hashes, overlays={p: source_hashes[p] for p in CHANGED_INPUTS},
        controller_sources=controls, whole_window_build_sha256=digest,
        whole_window_timing_sha256=bank.signature(reference),
        rebuilt_object_paths_sha256=bank.signature(object_paths(archived, grouped.BUILD_ROOT)),
        recipe=relocate_recipe(archived['recipe']))
    return fields, payload, original, archived


def harness():
    fixture = load('ple_tail_host_fixture', grouped.__file__)
    fixture.BUILD_ROOT, fixture.TREE, fixture.BUILD_KEY = ROOT, TREE, KEY
    fixture.HOST_ROOT, fixture.HOST_KEY = HOST_ROOT, HOST_KEY

    def inputs(revision):
        fields, payload, original, archived = build_inputs(revision)
        fields['host_fixture_recipe'] = fixture.host_recipe(
            fields['recipe']['configure'], original['toolchain'], fields['source_files'])
        return fields, payload, original, archived

    def context():
        ctx = load('ple_tail_native_build', early.base_build.__file__)
        ctx.KEY, ctx.ROOT, ctx.TREE, ctx.OVERLAYS = KEY, ROOT, TREE, CHANGED_TUS
        ctx.inputs = inputs
        existing_check = ctx.check

        def check(row, committed=True):
            original = existing_check(row, committed=committed)
            if row['stage'] == 'built':
                require(bank.signature(object_paths(row, ROOT)) == row['rebuilt_object_paths_sha256'],
                        'rebuild the complete original translation-unit set')
            return original

        ctx.check = check
        return ctx

    def prepare(ctx):
        require(not ROOT.exists() and KEY not in validate.committed(bank.RESULT),
                'inspect a retained candidate before preparing a new generation')
        revision = early.source.git(bank.P, 'rev-parse', 'HEAD').decode().strip()
        fields, payload, _, _ = inputs(revision)
        ROOT.mkdir(mode=0o700)
        for name in ('owned', 'tmp', 'cache'):
            (ROOT / name).mkdir(mode=0o700)
        for name, raw in payload.items():
            target = TREE / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        row = dict(fields, stage='prepared', commands=[], active=False, passed=False, complete=False,
                   ownership_closed=True,
                   scope='Same whole-window executable inputs plus opt-in bounded reader lookahead.',
                   retention='Keep for the owned host, native smoke and isolated lookahead comparison. Review at closure.')
        ctx.check(row, committed=False)
        ctx.save(row)

    ctx = context()
    ctx.prepare = lambda: prepare(ctx)
    fixture.build_context = lambda: ctx
    return ctx, fixture


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON, 'use the pinned controller interpreter')
    ctx, fixture = harness()
    if action == 'host':
        fixture.host_fixture()
    else:
        ctx.main(action)
