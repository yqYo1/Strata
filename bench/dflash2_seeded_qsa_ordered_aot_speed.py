"""Compare the isolated ordered-exp BMG build against the cache-seeded JIT build."""

import fcntl
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import dflash2_qsa_prefix_aot_speed as legacy
import dflash2_seeded_prefill_module as seeded
import dflash2_seeded_qsa_ordered_aot_build as build
import dflash2_seeded_qsa_ordered_aot_fixture as checked

bank, basis, require = legacy.bank, legacy.basis, legacy.require
KEY = 'dflash2_seeded_qsa_ordered_aot_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = str(Path(__file__).resolve().relative_to(bank.P))
PLAN = dict(legacy.PLAN,
    work='Same fresh 118785-token bench.sh requests, DFlash2 spec4, mode16 and 24 thinking-on outputs. '
         'Match early PLE scheduling, native work and runtime controls. Give every process a private copy '
         'of the same pinned NEO cache. Include seed copying, model startup and the short warm-up in launch-to-output.',
    scope='Change the two ordered-exp prefix entrypoints to the isolated BMG image. '
          'Verify the pre-exec cache input exactly and record any AOT cache changes. Require the JIT seed '
          'to remain unchanged. Close on the first source, work, ownership, validation or fault failure. '
          'Physical context, RESTORE and sustained decode use separate checks.')


def baseline():
    base = seeded.baseline()
    candidate = bank.previous.read(build.ROOT / 'record.json')
    require(build.legacy.retained.closed(candidate, 'built'), 'complete the isolated native build')
    build.check(candidate)
    digest = bank.signature(build.builder.compact(candidate))
    require(candidate['base_binary'] == base['binary'] and candidate['base_build_sha256'] == base['native_build_sha256'],
            'use the measured seeded reference and the isolated candidate built from it')
    proofs = {}
    for key in (checked.SMOKE, checked.SUFFIX):
        path = bank.B / key.replace('_', '-') / 'record.json'
        row = bank.previous.read(path)
        receipt = checked.probe.validation.committed(checked.probe.pti.RESULT, (key,))
        outcome, = row['outcomes']
        names = checked.EXPECTED if key == checked.SMOKE else checked.EXPECTED_SUFFIX
        require(checked.probe.compact(row) == receipt and build.legacy.retained.closed(row, 'closed')
                and row['build_sha256'] == digest and row['fixture'] == candidate['binaries'][checked.legacy.TARGET]
                and row['native_source_commit'] == candidate['native_source_commit']
                and row['reference_build_sha256'] == base['native_build_sha256']
                and all(row[k] == base[k] for k in ('boot', 'driver', 'runtime_manifest', 'native_validation_probe'))
                and set(outcome['trace']['formats']) == set(names)
                and all(v == ['native'] for v in outcome['trace']['formats'].values()) and not outcome['fresh_faults'],
                'require both same-build fixtures and the isolated native module identities')
        proofs[key] = bank.signature(receipt)
    identities = ('binary', 'native_source_commit', 'native_build_sha256')
    arms = {'control': {k: base[k] for k in identities},
            'aot': {'binary': candidate['binaries']['strata'], 'native_source_commit': candidate['native_source_commit'],
                    'native_build_sha256': digest}}
    return dict(base, arms=arms, fixtures_sha256=proofs)


def experiment(index=None):
    ctx = basis.core.source.device.load_module('seeded_ordered_exp_speed', legacy.__file__)
    ctx.KEY, ctx.ROOT, ctx.THIS, ctx.PLAN = KEY, ROOT, THIS, PLAN
    ctx.baseline, ctx.environment, ctx.request_route = baseline, seeded.environment, seeded.route
    original_pins, original_after = ctx.pins, ctx.after_execution
    donor = bank.previous.read(ROOT / 'record.json')['seed'] if index is not None else None

    def pins(revision):
        values = original_pins(revision)
        readers = (legacy.THIS, seeded.THIS, build.THIS, checked.THIS, checked.legacy.THIS,
                   seeded.cache.THIS, seeded.timing.THIS, seeded.reference.THIS)
        for name, raw in bank.stage.source.blobs(bank.P, revision, readers):
            require(raw == (bank.P / name).read_bytes(), 'changed seeded comparison input: ' + name)
            values[name] = bank.sha(bank.P / name)
        return values

    def observe_lifetime(outcome, stage, _):
        if stage == 'begin':
            start = time.monotonic_ns()
            outcome['benchmark_launch_monotonic_ns'] = start
            seeded.cache.driver_cache.private_copy(Path(donor['path']), ROOT / str(index) / 'neo', tuple(donor['inventory']))
            outcome['seed_copy_ns'] = time.monotonic_ns() - start

    def after_execution(outcome, row, case):
        original_after(outcome, row, case)
        inventory = seeded.cache.driver_cache.inventory(Path(case['root']) / 'neo')
        require(case['arm'] == 'aot' or inventory == tuple(row['seed']['inventory']), 'the JIT seed changed')
        outcome['cache_after'] = list(inventory)

    ctx.pins, ctx.observe_lifetime, ctx.after_execution = pins, observe_lifetime, after_execution
    return ctx


if __name__ == '__main__':
    (action,) = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON
            and action in ('prepare', 'host', *map(str, range(len(legacy.ORDER)))), 'use pinned Python and a planned stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build.builder.guards.no_model_owners([])
        ctx = experiment(int(action) if action.isdigit() else None)
        if action == 'prepare':
            ctx.prepare()
        elif action == 'host':
            basis.comparison.host(SimpleNamespace(ROOT=ROOT, current=ctx.current, save=ctx.save, environment=ctx.environment))
        else:
            ctx.run(int(action))
