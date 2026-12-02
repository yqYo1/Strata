"""Attribute warmup residency on the exact two-pass build plus the device observer."""

from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_mode16_warmup_memory as warmup
import dflash2_prefill_warmup_footprint_check as fixture


bank, basis, require = warmup.bank, warmup.basis, warmup.require
KEY = 'dflash2_prefill_warmup_footprint_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORDER = ('plain', 'observed', 'observed', 'plain')
SELECTOR = 'STRATA_SYCL_DFLASH2_ALLOCATION_FOOTPRINT'
PHASES = ('before-reset', 'after-reset', 'after-activation', 'after-decode')
PREFIX = 'strata DFlash2 allocation footprint: '
RECORD = re.compile(r'^' + re.escape(PREFIX)
                    + r'phase=([a-z-]+) prompt=(\d+) read_from=(\d+) '
                      r'device_allocations=(\d+) requested_device_bytes=(\d+)$', re.M)
RESIDENCY_TOLERANCE = 32 << 20
BASE = ('boot', 'driver', 'environment_template', 'native_validation_probe', 'configuration',
        'model_assets', 'runtime_manifest', 'template', 'ordinary_control', 'dflash2_assets',
        'validated_dflash2_args', 'python_contract', 'python_selected')
PLAN = dict(warmup.PLAN, order=list(ORDER), histories={'standard': warmup.INPUT_CASE['standard']},
            scope='Four fresh standard warmups on one coherent build, with only the ledger observer '
                  'toggled before exec. Record per-client Xe residency after requests and the in-process '
                  'requested bytes before reset, after reset, after activation and after checked decode.',
            comparison='Require exact previous warmup work and opposite process order. Use 32 MiB as the '
                       'maximum permitted divergence from the original resident growth on each request '
                       'and between matched arms. Preserve all samples if that reproduction screen fails. '
                       'Logical requested bytes and Xe resident bytes have different accounting scopes.',
            limits='No clean speed claim, long-prompt admission or allocation-owner change in this campaign.')


def baseline():
    native = fixture.build_reference()
    previous = fixture.reference(native)
    gate = basis.validation.committed(bank.RESULT, (fixture.KEY,))
    identity = bank.signature(bank.builder.compact(native))
    require(gate['stage'] == 'closed' and gate['passed'] and gate['ownership_closed'] and not gate['active']
            and gate['plan']['build_sha256'] == identity and gate['plan']['fixture'] == native['binaries']['sycl_dflash2_test']
            and gate['outcome']['exit_code'] == 0 and gate['outcome']['fresh_faults'] == [],
            'require the traced device allocation fixture on this exact build')
    return dict({key: previous[key] for key in BASE}, binary=native['binaries']['strata'],
                native_source_commit=native['native_source_commit'], native_build_sha256=identity,
                warmup_result_sha256=native['warmup_result_sha256'], fixture_result_sha256=bank.signature(gate))


def standard(plan):
    return dict(plan, arm='standard')


def environment(row, plan):
    env = warmup.environment(row, standard(plan))
    require(SELECTOR not in env and plan['arm'] in ORDER, 'unexpected allocation observer policy')
    return dict(env, **{SELECTOR: '1' if plan['arm'] == 'observed' else '0'})


def request_memory(text, read, generated, plan):
    info = warmup.request_memory(text, read, generated)
    captures = RECORD.findall(text)
    require(text.count(PREFIX) == len(captures), 'malformed allocation-footprint record')
    observed = plan['arm'] == 'observed'
    require(tuple(row[0] for row in captures) == (PHASES if observed else ()),
            'unexpected, incomplete or reordered device-allocation observations')
    if observed:
        footprint = {}
        for phase, prompt, reused, count, size in captures:
            require(int(prompt) == read and int(reused) == 0 and 0 < int(count) <= int(size),
                    'allocation observation disagrees with the warmup extent')
            footprint[phase] = dict(count=int(count), bytes=int(size))
        info['allocation_footprint'] = footprint
    return info


def work(process):
    keys = ('read_tokens', 'generated_tokens', 'drafts_accepted', 'drafts_offered', 'drafter_bytes')
    return [tuple(request[k] for k in keys) for request in process['native_requests']]


def growth(process):
    ready, *requests = [sample['memory_bytes']['drm-resident-vram0'] for sample in process['snapshots']]
    require(len(requests) == len(warmup.REQUESTS), 'complete four-request Xe coverage required')
    return [current - ready for current in requests]


def allocation_changes(process):
    samples = [request['allocation_footprint'] for request in process['native_requests']]
    after_chat = samples[0]['after-decode']['bytes']
    return [dict(reset_delta_bytes=s['after-reset']['bytes'] - s['before-reset']['bytes'],
                 activation_delta_bytes=s['after-activation']['bytes'] - s['after-reset']['bytes'],
                 decode_delta_bytes=s['after-decode']['bytes'] - s['after-activation']['bytes'],
                 end_delta_from_chat_bytes=s['after-decode']['bytes'] - after_chat) for s in samples]


def decide(processes):
    require(tuple(p['arm'] for p in processes) == ORDER and all(p['passed'] for p in processes)
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks'])
                     for p in processes}) == len(ORDER), 'need four independent completed processes')
    original = basis.validation.committed(bank.RESULT, (warmup.KEY,))
    left, right = (original['processes'][i] for i in (1, 2))
    matched_work = all(work(p) == work(left) == work(right) for p in processes)
    curves = [growth(p) for p in processes]
    matched = []
    for a, b, old in ((0, 1, left), (3, 2, right)):
        original_curve = growth(old)
        gaps = dict(plain_vs_original=[new - old for new, old in zip(curves[a], original_curve, strict=True)],
                    observed_vs_original=[new - old for new, old in zip(curves[b], original_curve, strict=True)],
                    observed_vs_plain=[on - off for off, on in zip(curves[a], curves[b], strict=True)])
        passed = all(abs(n) <= RESIDENCY_TOLERANCE for values in gaps.values() for n in values)
        matched.append(dict(residency_reproduced=passed, gaps=gaps,
                            registered_changes=allocation_changes(processes[b])))
    return dict(resident_growth_bytes=curves, pairs=matched, matched_work=matched_work,
                residency_reproduced=all(pair['residency_reproduced'] for pair in matched),
                attribution_eligible=matched_work and all(pair['residency_reproduced'] for pair in matched),
                clean_speed_qualified=False)


def experiment():
    ctx = warmup.experiment()
    ctx.KEY, ctx.ROOT, ctx.THIS, ctx.ORDER = KEY, ROOT, THIS, ORDER
    ctx.protocol, ctx.baseline, ctx.environment = PLAN, baseline, environment
    ctx.command = lambda plan: warmup.command(standard(plan))
    ctx.history = lambda _: 'standard'
    ctx.request_memory, ctx.decide = request_memory, decide
    ctx.pins = warmup.sweep.sweep.adapters.pin_reader(ctx.pins, (THIS, fixture.THIS, fixture.native.THIS))
    return ctx


if __name__ == '__main__':
    warmup.clock.main(experiment())
