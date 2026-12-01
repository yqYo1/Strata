"""Verify the repaired SYCL KV stage on repeated standard warmups."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_owned_kv_stage_build as build
import dflash2_prefill_warmup_footprint as observed


bank, basis, require = build.bank, build.basis, build.require
warmup, fixture = observed.warmup, observed.fixture
KEY = 'dflash2_prefill_owned_kv_stage_warmup_v1'
ROOT = bank.B / KEY.replace('_', '-')
DEVICE_KEY = 'dflash2_prefill_owned_kv_stage_device_v1'
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORDER = ('observed', 'observed')
PLAN = dict(observed.PLAN, order=list(ORDER),
            scope='Two independent processes on the single-change B570 build. Repeat the four official '
                  'standard warmups with the allocation observer enabled and the same startup settings.',
            comparison='Require the original prompt, generated and draft work. Across the three '
                       'relayouts after chat, require no growth in the registered byte or allocation '
                       'count at activation and end of decode. Verify exactly the original drafter '
                       'reset and activation bytes. Compare each client residency series with its own '
                       'startup-adjusted original observed sample before evaluating actual long admission.')


def build_reference():
    native = bank.previous.read(build.ROOT / 'record.json')
    require(build.observer.parent.overlay.reference.closed(native, 'built'),
            'complete the exact repaired B570 build first')
    build.context().check(native)
    return native


def device_check():
    ctx = basis.core.source.device.load_module('repaired_kv_stage_device', fixture.__file__)
    ctx.KEY, ctx.ROOT, ctx.build_reference = DEVICE_KEY, bank.B / DEVICE_KEY.replace('_', '-'), build_reference
    ctx.SOURCES = (*ctx.SOURCES, THIS, build.THIS)
    return ctx


def baseline():
    native = build_reference()
    prior = fixture.reference(native)
    gate = basis.validation.committed(bank.RESULT, (DEVICE_KEY,))
    identity = bank.signature(bank.builder.compact(native))
    require(gate['stage'] == 'closed' and gate['passed'] and gate['ownership_closed'] and not gate['active']
            and gate['plan']['build_sha256'] == identity and gate['plan']['fixture'] == native['binaries']['sycl_dflash2_test']
            and gate['outcome']['exit_code'] == 0 and gate['outcome']['fresh_faults'] == [],
            'qualify the repaired same-build footprint executable before warmup')
    return dict({key: prior[key] for key in observed.BASE}, binary=native['binaries']['strata'],
                native_source_commit=native['native_source_commit'], native_build_sha256=identity,
                warmup_result_sha256=native['warmup_result_sha256'], fixture_result_sha256=bank.signature(gate),
                lifetime_evidence_sha256=native['lifetime_evidence_sha256'])


def duplicates_retired(process):
    original, *later = [request['allocation_footprint'] for request in process['native_requests']]
    end = original['after-decode']
    base = original['after-reset']
    return all(f['before-reset'] == end and f['after-reset'] == base
               and f['after-activation'] == end and f['after-decode'] == end for f in later)


def decide(processes):
    prior = basis.validation.committed(bank.RESULT, (build.REFERENCE,))
    controls = [p for p in prior['processes'] if p['arm'] == 'observed']
    independent = len({(p['native_identity']['pid'], p['native_identity']['start_ticks'])
                       for p in processes}) == len(ORDER)
    require(len(controls) == len(processes) == len(ORDER) and independent
            and all(p['passed'] for p in processes), 'require both independent repaired warmups')
    pairs = []
    for control, candidate in zip(controls, processes, strict=True):
        before, after = observed.growth(control), observed.growth(candidate)
        original, repaired = observed.allocation_changes(control), observed.allocation_changes(candidate)
        matched = observed.work(control) == observed.work(candidate)
        same_drafter = repaired[0] == original[0] and all(
            old['reset_delta_bytes'] == new['reset_delta_bytes'] ==
            -candidate['native_requests'][index]['drafter_bytes']
            for index, (old, new) in enumerate(zip(original[1:], repaired[1:], strict=True), start=1))
        pairs.append(dict(matched_work=matched, same_drafter=same_drafter, stage_reused=duplicates_retired(candidate),
                          original_registered=original, repaired_registered=repaired,
                          before_resident_growth_bytes=before, after_resident_growth_bytes=after,
                          saved_resident_growth_bytes=[a - b for a, b in zip(before, after, strict=True)]))
    return dict(pairs=pairs, lifetime_screen_passed=all(
                p['matched_work'] and p['same_drafter'] and p['stage_reused'] for p in pairs),
                clean_speed_qualified=False)


def experiment():
    ctx = observed.experiment()
    ctx.KEY, ctx.ROOT, ctx.THIS, ctx.ORDER = KEY, ROOT, THIS, ORDER
    ctx.protocol, ctx.baseline, ctx.decide = PLAN, baseline, decide
    ctx.pins = warmup.sweep.sweep.adapters.pin_reader(ctx.pins, (THIS, build.THIS, observed.THIS))
    return ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    if action in ('device-prepare', 'device-run'):
        require(sys.executable == basis.reference.model.PYTHON, 'use the pinned Python')
        with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            bank.builder.guards.no_model_owners([])
            check = device_check()
            (check.prepare if action == 'device-prepare' else check.run)()
    else:
        warmup.clock.main(experiment())
