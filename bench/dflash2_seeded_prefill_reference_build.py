"""Recover the measured early-PLE ELF for the seeded module bracket."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_ple_early_build as early

bank, builder, require = early.bank, early.builder, early.require
THIS = str(Path(__file__).resolve().relative_to(bank.P))
KEY = 'dflash2_seeded_prefill_reference_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
TIMING_COMMIT = 'a68dbc97dcd6efd45b61b0360028723877a4b539'
ARCHIVE_SHA = '0cc9539f3d02fd08e5e284400bf30be6db7422a2672eaae49f20ee7e7e6cb70f'


def identity(binaries):
    return {name: (row['sha256'], row['bytes']) for name, row in binaries.items()}


def archived():
    path = early.ROOT / 'record.json'
    row = bank.previous.read(path)
    require(bank.sha(path) == ARCHIVE_SHA and early.wait.retained.closed(row, 'built')
            and builder.compact(row) == bank.previous.historic(TIMING_COMMIT, early.KEY)
            and row['native_source_commit'] == early.SOURCE,
            'recover the sealed early-PLE engine and recipe')
    return row


def context():
    load = bank.basis.core.source.device.load_module
    recipe = load('seeded_prefill_reference_recipe', early.__file__)
    recipe.KEY, recipe.ROOT, recipe.TREE = KEY, ROOT, ROOT / 'source'
    original_inputs = recipe.inputs

    def inputs(revision):
        fields, payload, original, base = original_inputs(revision)
        prior = archived()
        tracked = dict(early.source.blobs(bank.P, revision, (THIS,)))[THIS]
        require(tracked == (bank.P / THIS).read_bytes()
                and fields['source_files'] == prior['source_files'],
                'use the committed recovery controller and identical native preimages')
        fields['controller_sources'][THIS] = bank.sha(bank.P / THIS)
        fields['archive_build_sha256'] = bank.signature(builder.compact(prior))
        return fields, payload, original, base

    recipe.inputs = inputs
    ctx = recipe.context()
    underlying_check, underlying_save = ctx.check, ctx.save

    def check(row, committed=True):
        original = underlying_check(row, committed)
        if row['stage'] == 'built':
            require(identity(row['binaries']) == identity(archived()['binaries']),
                    'all reproduced executables must match the exact seeded timing reference')
        return original

    def save(row):
        if row['stage'] == 'prepared':
            row['scope'] = 'Rebuild the original early-PLE engine for the seeded module-creation bracket.'
            row['retention'] = ('Keep this exact reference through the owned same-build bracket. '
                                'Review it when the bracket closes, alongside the primary fallback.')
        underlying_save(row)

    ctx.check, ctx.save = check, save
    return ctx


if __name__ == '__main__':
    (action,) = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON, 'use the pinned build interpreter')
    context().main(action)
