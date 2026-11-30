"""Measure the long DFlash2 cost of freeing resident KV space."""

from pathlib import Path
import re
import statistics
import sys

sys.dont_write_bytecode = True
import dflash2_decode_small_kv_restore as restore
import dflash2_prefill_ple_prefix_successor_continuation as prior

physical, admission, bank = restore.physical, restore.admission, restore.bank
primary, require = prior.primary, restore.require
validation = admission.validation
THIS = str(Path(__file__).resolve().relative_to(bank.P))
KEY = 'dflash2_decode_small_kv_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('standard', 'smaller', 'smaller', 'standard', 'standard', 'smaller')
REFERENCE_SHA = '5e31c2c0605c2e6f19deaffd25710e68b57f78a491047f2b4fe71e32c3424711'
RESIDENT = re.compile(r'^strata generate: KV streaming: (\d+) of 262144 cells per QSA layer in VRAM, '
                      r'the K/V in \d+\.\d+ GiB of pinned RAM$', re.M)
PLAN = dict(prior.PLAN, order=list(ORDER),
            scope='Three independent opposite-order pairs on the exact direct-reader thinking code workload. '
                  'Use one executable, the same requested 12288 cells and 1256 fixed expert slots. Change only '
                  'the immutable resident-floor selector.',
            decision='Compare the median paired prompt and TTFT ratios and geometric mean TG ratio at matched '
                     'work. Advance the capacity-only route if prompt and TTFT ratios do not exceed 1 and TG '
                     'ratio is at least 1. Retain losses and use the capacity cost for a separate expert-budget '
                     'comparison. Report rounded requested page payload and exact lookup counts.',
            limits='First long request after the original warmups. No physical bus or miss service attribution, '
                   'weak workload or agent qualification follows from this screen.')


def reference():
    path = prior.ROOT / 'record.json'
    row = bank.previous.read(path)
    require(bank.sha(path) == REFERENCE_SHA and prior.timing.wait.retained.closed(row, 'closed')
            and row['decision']['strong_case_confirmed'] and row['plans'][0]['arm'] == 'direct',
            'recover the sealed V3 direct-reader code workload')
    return row


def baseline():
    native, admission_proof = physical.qualified()
    capacity = validation.committed(bank.RESULT, (physical.KEY,))
    live = validation.committed(bank.RESULT, (restore.KEY,))
    old = reference()
    require(all(prior.timing.wait.retained.closed(r, 'closed') for r in (capacity, live))
            and live['physical_sha256'] == bank.signature(capacity)
            and live['binary'] == admission_proof['binary'] == native['binaries']['strata']
            and live['native_build_sha256'] == admission_proof['native_build_sha256']
            and all(live['outcomes'][arm]['resident_kv_cells'] == int(admission.RESIDENCY[arm])
                    for arm in admission.ORDER)
            and old['binary'] == native['base_binary']
            and all(old[k] == live[k] for k in ('runtime_manifest', 'driver', 'boot')),
            'require the same-build final slot and matched live restore')
    sample, = (s for s in old['processes'][0]['evidence']['samples'] if s.get('workload') == prior.WORKLOAD)
    keys = ('boot', 'driver', 'environment_template', 'native_validation_probe', 'configuration', 'model_assets',
            'runtime_manifest', 'template', 'ordinary_control', 'dflash2_assets', 'validated_dflash2_args',
            'python_contract', 'python_selected', 'selected_arm')
    return dict({k: old[k] for k in keys}, binary=native['binaries']['strata'],
                native_source_commit=native['native_source_commit'], native_context_qualified=True,
                native_build_sha256=admission_proof['native_build_sha256'], restore_sha256=bank.signature(live),
                expected_request={k: sample[k] for k in ('read_tokens', 'request_sha256')})


def routes(text, samples, arm):
    checked = prior.routes(text, samples, 'direct')
    long, = (s for s in samples if s.get('workload') == prior.WORKLOAD)
    expected = bank.previous.read(ROOT / 'record.json')['expected_request']
    require(all(long[k] == v for k, v in expected.items())
            and RESIDENT.findall(text) == [admission.RESIDENCY[arm]], 'actual resident or request extent changed')
    headers = list(re.finditer(primary.footer.HEADER, text, re.M))
    require(len(headers) == len(samples) and samples[-1] == long, 'expected the timed code request last')
    hits, lookups, mib = physical.physical.upload.capacity.one(text[headers[-1].end():],
                                                               admission.KV_STATS.pattern, 'code KV footer')
    require(int(lookups) > 0 and 0 <= float(hits) <= 100
            and not any('OVERFLOW' in line for line in text.splitlines()
                        if line.startswith('strata serve: KV streaming:')), 'malformed KV streaming result')
    checked[prior.WORKLOAD]['kv_pool'] = dict(lookups=int(lookups), hit_percent=float(hits), requested_mib=float(mib))
    return checked


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER
            and all(p['passed'] and p['complete'] and p['ownership_closed'] and p['native_exit_code'] == 0
                    and not p['fresh_faults'] for p in processes)
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(ORDER),
            'require independent completed processes in the committed order')
    pairs = []
    for left, right in zip(processes[::2], processes[1::2], strict=True):
        a, b = (left, right) if left['arm'] == 'standard' else (right, left)
        x, y = (p['evidence']['samples'][-1] for p in (a, b))
        ar, br = (p['routes'][prior.WORKLOAD] for p in (a, b))
        tg = [p['evidence']['decode_rates'][prior.WORKLOAD] for p in (a, b)]
        pairs.append(dict(tg=tg, tg_ratio=tg[1] / tg[0], prefill_time_ratio=y['prompt_ms'] / x['prompt_ms'],
                          ttft_ratio=y['ttft_s'] / x['ttft_s'], kv=[ar['kv_pool'], br['kv_pool']],
                          strong=all(s['drafts_offered'] > 0 and s['drafts_accepted'] / s['drafts_offered'] >= .60
                                     for s in (x, y)),
                          matched=all(x[k] == y[k] for k in ('request_sha256', *prior.split.WORK_FIELDS,
                                                              'output_sha256', 'reasoning_sha256'))
                          and all(ar[k] == br[k] for k in (*prior.PREFILL_WORK, 'expert_work'))
                          and ar['kv_pool']['lookups'] == br['kv_pool']['lookups']))
    tg_ratio = statistics.geometric_mean(p['tg_ratio'] for p in pairs)
    prefill = all(statistics.median(p[k] for p in pairs) <= 1 for k in ('prefill_time_ratio', 'ttft_ratio'))
    return dict(pairs=pairs, tg_geomean_ratio=tg_ratio, prefill_preserved=prefill,
                capacity_preserved=all(p['matched'] and p['strong'] for p in pairs) and prefill and tg_ratio >= 1,
                sustained_70_smaller_all_samples=all(p['tg'][1] >= 70 for p in pairs), adopted=False)


def experiment():
    old = prior.experiment()
    ctx = primary.experiment()
    verify = ctx.current
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.baseline, ctx.command, ctx.routes, ctx.protocol = baseline, prior.command, routes, PLAN
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = prior.read_suite, decision

    def configuration(row, plan):
        base = old.configuration(row, plan)
        return dict(base, args=physical.with_small_request(base['args']))

    def environment(row, plan):
        env = old.environment(row, dict(plan, arm='direct'))
        require(admission.FLAG not in env and env[prior.timing.SELECTOR] == '0'
                and env.get('STRATA_SYCL_DECODE_KV_COALESCED', '0') == '0',
                'require the frozen direct reader and scalar KV')
        return dict(env, **{admission.FLAG: str(int(plan['arm'] == 'smaller'))})

    def pins(revision):
        values = old.pins(revision)
        require(all(values.get(k) == v for k, v in reference()['sources'].items()),
                'the original workload or transitive benchmark runner changed')
        for path in (THIS, restore.THIS, restore.reference.restore.THIS, physical.THIS, admission.THIS,
                     physical.build.THIS, physical.build.retained.THIS):
            require((bank.P / path).read_bytes() == validation.git('show', f'{revision}:{path}'),
                    'commit the exact residency comparison input: ' + path)
            values[path] = bank.sha(bank.P / path)
        return values

    def current(row):
        verified = verify(row)
        original = reference()
        donor = original['plans'][0]
        old_env = old.environment(original, donor)
        require(bank.signature(old_env) == donor['environment_sha256'], 'the reference environment changed')
        for plan in row['plans']:
            env = environment(row, plan)
            expected = [arg.replace(donor['root'], plan['root']) for arg in donor['command']]
            expected[expected.index('--port') + 1] = str(plan['port'])
            before = old.configuration(dict(original, binary=row['binary']), plan)
            require(expected == plan['command']
                    and env.pop(admission.FLAG) == str(int(plan['arm'] == 'smaller'))
                    and env == {k: v.replace(donor['root'], plan['root']) for k, v in old_env.items()}
                    and configuration(row, plan) == dict(before, args=physical.with_small_request(before['args'])),
                    'the measured code launch changed outside the residency experiment')
        return verified

    ctx.configuration, ctx.environment, ctx.pins, ctx.current = configuration, environment, pins, current
    return ctx


if __name__ == '__main__':
    primary.clock.main(experiment())
