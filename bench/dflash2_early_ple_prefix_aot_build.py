"""Build the early-PLE reference and its B570-prefix AOT counterpart."""

import fcntl
from pathlib import Path
import sys

import dflash2_prefill_ple_early_build as early
import dflash2_qsa_prefix_aot_build as aot
import dflash2_qsa_prefix_aot_continuation as sustained


bank, builder, require = aot.bank, aot.builder, aot.require
basis, source = bank.basis, aot.source
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
CONTROL_KEY = 'dflash2_early_ple_reference_native_v1'
CANDIDATE_KEY = 'dflash2_early_ple_prefix_aot_native_v1'
EARLY_EVIDENCE, AOT_EVIDENCE = 'a68dbc97d', '4a190d542'
EARLY_RECORD_SHA = '0cc9539f3d02fd08e5e284400bf30be6db7422a2672eaae49f20ee7e7e6cb70f'
COMBINED_SOURCES_SHA = '039f1c87daf6c4a80fd8c00107950fe5a060a0ea0d33f7774c20a6dfd58f335b'
EARLY_PATHS = (*early.OVERLAYS, 'src/prefill/cold_host_phases.hpp')
load_module = basis.core.source.device.load_module


def continuation_proof():
    row = basis.validation.committed(bank.RESULT, (sustained.KEY,))
    keys = {arm: sustained.experiment(arm).KEY for arm in sustained.ARMS}
    arms = {arm: basis.validation.committed(bank.RESULT, (key,)) for arm, key in keys.items()}
    evidence = {arm: dict(key=key, sha256=bank.signature(arms[arm])) for arm, key in keys.items()}
    require(all(aot.retained.closed(result, 'closed') for result in arms.values())
            and row['plan'] == sustained.PLAN and row['evidence'] == evidence
            and row['candidate'] == arms['aot']['binary']
            and row['decision'] == sustained.decision(arms) and row['decision']['decode_preserved'],
            'finish the isolated AOT sustained decode preservation check')
    return bank.signature(row)


def early_record():
    path = early.ROOT / 'record.json'
    row = bank.previous.read(path)
    require(bank.sha(path) == EARLY_RECORD_SHA and aot.retained.closed(row, 'built')
            and builder.compact(row) == bank.previous.historic(EARLY_EVIDENCE, early.KEY)
            and row['native_source_commit'] == early.SOURCE,
            'recover the exact measured early-PLE generation and recipe')
    return row


def project(primary_record, prefix, ple):
    base = primary_record['source_files']
    prefix_delta = {p for p, digest in prefix['source_files'].items() if base.get(p) != digest}
    ple_delta = {p for p, digest in ple['source_files'].items() if base.get(p) != digest}
    require(base.keys() <= prefix['source_files'].keys() and base.keys() <= ple['source_files'].keys()
            and prefix_delta == {aot.BACKEND, aot.RULES} and ple_delta == set(EARLY_PATHS),
            'use only the independently measured early-PLE and prefix-AOT source changes')
    combined = dict(prefix['source_files'])
    combined.update({p: ple['source_files'][p] for p in EARLY_PATHS})
    require(len(combined) == 1329 and bank.signature(combined) == COMBINED_SOURCES_SHA,
            'combined native source manifest differs from the verified composition')
    return combined


def control():
    recipe = load_module('early_ple_reference_recipe', early.__file__)
    recipe.KEY = CONTROL_KEY
    recipe.ROOT = bank.B / CONTROL_KEY.replace('_', '-')
    recipe.TREE = recipe.ROOT / 'source'
    original_inputs = recipe.inputs

    def inputs(revision):
        proven = continuation_proof()
        fields, payload, original, archived = original_inputs(revision)
        baseline = early_record()
        raw = dict(source.blobs(bank.P, revision, (THIS,)))[THIS]
        require(raw == (bank.P / THIS).read_bytes()
                and fields['source_files'] == baseline['source_files'],
                'pin the committed reference controller and source projection')
        fields['controller_sources'][THIS] = bank.sha(bank.P / THIS)
        fields['continuation_sha256'] = proven
        return fields, payload, original, archived

    recipe.inputs = inputs
    return recipe.context()


def candidate():
    ctx = load_module('early_ple_prefix_aot_recipe', aot.__file__)
    ctx.KEY = CANDIDATE_KEY
    ctx.ROOT = bank.B / CANDIDATE_KEY.replace('_', '-')
    ctx.TREE = ctx.ROOT / 'source'
    ctx.CONTROLLERS = (*ctx.CONTROLLERS, THIS, early.THIS, sustained.THIS)
    original_inputs, original_check, original_save = ctx.inputs, ctx.check, ctx.save

    def inputs(revision):
        proven = continuation_proof()
        fields, payload, native, primary = original_inputs(revision)
        ple = early_record()
        prefix = bank.previous.read(aot.ROOT / 'record.json')
        expected = project(primary, prefix, ple)
        require(aot.retained.closed(prefix, 'built') and builder.compact(prefix)
                == bank.previous.historic(AOT_EVIDENCE, aot.KEY)
                and prefix['source_files'] == fields['source_files']
                and all(ple[key] == prefix[key] for key in ('native_base_commit', 'foundation', 'build_tools',
                                                            'external_inputs', 'base_build_sha256', 'driver')),
                'use the same measured primary base, compiler inputs and AOT source')
        overlay = dict(source.blobs(bank.P, ple['native_source_commit'], EARLY_PATHS))
        payload.update(overlay)
        require(bank.stage.hashed(payload) == expected, 'the recovered early-PLE source bytes differ')
        fields['source_files'] = expected
        fields['projection'].update(early_source_commit=ple['native_source_commit'],
                                    early_overlays=bank.stage.hashed(overlay),
                                    early_evidence=EARLY_EVIDENCE, aot_evidence=AOT_EVIDENCE)
        fields['continuation_sha256'] = proven
        return fields, payload, native, primary

    def check(row, committed=True):
        original = original_check(row, committed=committed)
        if row['stage'] == 'built':
            compiled = row['actual_inputs']['compiled']
            require(all(compiled.get(str(ctx.TREE / p)) == row['source_files'][p] for p in EARLY_PATHS),
                    'the early-PLE caller and header closure must be recompiled')
        return original

    def save(row):
        if row['stage'] == 'prepared':
            row['scope'] = 'Compile the isolated B570 prefix unit with the exact early-PLE host schedule.'
            row['retention'] = ('Keep the fallback and both early-PLE arms through their imminent matched prefill '
                                'comparison. Review at the first failed gate or comparison closure.')
        original_save(row)

    ctx.inputs, ctx.check, ctx.save = inputs, check, save
    return ctx


def main(arm, action):
    require(sys.executable == basis.reference.model.PYTHON and arm in ('control', 'aot')
            and action in ('prepare', 'configure', 'compile'), 'select one planned early-PLE build stage')
    if arm == 'control':
        control().main(action)
        return
    ctx = candidate()
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        builder.ROOT, builder.KEY, builder.TARGETS = ctx.ROOT, ctx.KEY, ctx.TARGETS
        builder.check, builder.save = ctx.check, ctx.save
        if action == 'prepare':
            ctx.prepare()
        else:
            builder.execute(action)


if __name__ == '__main__':
    main(*sys.argv[1:])
