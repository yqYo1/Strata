"""Compare packed and reference QSA selection on sustained DFlash2 decode."""

from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True
import dflash2_decode_qsa_packed_admission as admission

build, bank, require = admission.build, admission.bank, admission.require
prior, validation = admission.donor, admission.validation
primary, workload = prior.primary, prior.WORKLOAD
THIS = str(Path(__file__).resolve().relative_to(bank.P))
KEY = 'dflash2_decode_qsa_packed_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('reference', 'packed', 'packed', 'reference', 'reference', 'packed')
REFERENCE_SHA = '5e31c2c0605c2e6f19deaffd25710e68b57f78a491047f2b4fe71e32c3424711'
PLAN = dict(prior.PLAN, order=list(ORDER),
            scope='Three opposite-order process pairs on the same executable. Use the exact V3 direct-reader '
                  'regular-code benchmark and change only the packed QSA choice before exec.',
            route='Require the original long prefill, direct PLE, short warmup, native placement and spec4. '
                  'Check every finalized prompt and decode graph and cover width four. Finalized graphs may '
                  'carry from the warmup into the sustained request.',
            decision='Require matched work and strong draft acceptance in all six sustained cases. A gain needs '
                     'more than one faster pair and a paired TG geometric mean above one. The median paired '
                     'prefill-time and TTFT ratios must each be at most one for advancement. Retain every '
                     'PP, TG and TTFT observation with its request and draft counts.',
            limits='The strong workload screen does not decide weak acceptance, physical context, RESTORE, '
                   'agent performance or model adoption.')


def reference():
    path = prior.ROOT / 'record.json'
    require(bank.sha(path) == REFERENCE_SHA, 'the sealed V3 regular-code comparison changed')
    row = bank.previous.read(path)
    require(build.timing.wait.retained.closed(row, 'closed') and row['decision']['strong_case_confirmed']
            and row['plans'][0]['arm'] == 'direct', 'require the completed V3 code direct-reader control')
    return row


def baseline():
    native = bank.previous.read(build.ROOT / 'record.json')
    require(build.timing.wait.retained.closed(native, 'built'), 'finish the coherent packed-selector build')
    build.context().check(native)
    proof = validation.committed(bank.RESULT, (admission.KEY,))
    identity = bank.signature(build.builder.compact(native))
    require(proof == bank.previous.read(admission.ROOT / 'record.json')
            and proof['stage'] == 'closed' and proof['complete'] and proof['passed'] and proof['ownership_closed']
            and proof['build_sha256'] == identity
            and proof['native_source_commit'] == native['native_source_commit']
            and tuple(proof['outcomes']) == admission.ORDER
            and all(p['passed'] and p['ownership_closed'] and not p['fresh_faults'] for p in proof['outcomes'].values())
            and all(proof['cases'][name]['executable'] == native['binaries']['strata']
                    for name in ('reference', 'packed')), 'the native pair must pass same-build admission')
    old = reference()
    require(old['binary'] == native['base_binary'] and old['native_build_sha256'] == native['base_build_sha256']
            and all(old[k] == proof[k] for k in ('runtime_manifest', 'boot', 'driver')),
            'the archived model, qualified runtime or measured V3 source changed')
    original, = (s for s in old['processes'][0]['evidence']['samples'] if s.get('workload') == workload)
    fields = ('boot', 'driver', 'environment_template', 'native_validation_probe', 'configuration', 'model_assets',
              'runtime_manifest', 'template', 'ordinary_control', 'dflash2_assets', 'validated_dflash2_args',
              'python_contract', 'python_selected', 'selected_arm')
    return dict({k: old[k] for k in fields}, binary=native['binaries']['strata'],
                native_source_commit=native['native_source_commit'], native_context_qualified=False,
                native_build_sha256=identity, admission_sha256=bank.signature(proof),
                v3_code_reference_sha256=REFERENCE_SHA,
                expected_request={k: original[k] for k in ('request_sha256', 'read_tokens')})


def routes(text, samples, arm):
    checked = prior.routes(text, samples, 'direct')
    actual, = (s for s in samples if s.get('workload') == workload)
    expected = bank.previous.read(ROOT / 'record.json')['expected_request']
    require(all(actual[k] == value for k, value in expected.items()), 'the exact archived code request changed')
    captures = admission.routes(text, arm == 'packed')
    require(any(c['phase'] == 'decode' and c['width'] == 4 for c in captures), 'no spec4 decode capture')
    return dict(checked, selector_captures=captures)


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER and all(p['passed'] and p['complete']
            and p['ownership_closed'] and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in processes)
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(ORDER),
            'require independent clean code processes in the predeclared order')
    pairs = []
    for left, right in zip(processes[::2], processes[1::2], strict=True):
        ref, packed = (left, right) if left['arm'] == 'reference' else (right, left)
        a, b = (next(s for s in p['evidence']['samples'] if s.get('workload') == workload) for p in (ref, packed))
        ra, rb = (p['routes'][workload] for p in (ref, packed))
        tg = [p['evidence']['decode_rates'][workload] for p in (ref, packed)]
        pairs.append(dict(tg=tg, tg_ratio=tg[1] / tg[0],
                          prefill_time_ratio=b['prompt_ms'] / a['prompt_ms'], ttft_ratio=b['ttft_s'] / a['ttft_s'],
                          acceptance=[s['drafts_accepted'] / s['drafts_offered'] for s in (a, b)],
                          matched_work=all(a[k] == b[k] for k in ('request_sha256', *prior.split.WORK_FIELDS))
                          and all(ra[k] == rb[k] for k in (*prior.PREFILL_WORK, 'expert_work')),
                          same_output=all(a[k] == b[k] for k in ('output_sha256', 'reasoning_sha256'))))
    tg_ratio = statistics.geometric_mean(p['tg_ratio'] for p in pairs)
    strong = min(min(p['acceptance']) for p in pairs) >= .60
    gain = (strong and all(p['matched_work'] for p in pairs)
            and sum(p['tg_ratio'] > 1 for p in pairs) >= 2 and tg_ratio > 1)
    preserved = all(statistics.median(p[k] for p in pairs) <= 1 for k in ('prefill_time_ratio', 'ttft_ratio'))
    return dict(pairs=pairs, tg_geomean_ratio=tg_ratio, strong_case_confirmed=strong,
                repeatable_gain=gain, prefill_preserved=preserved, eligible_for_qualification=gain and preserved,
                sustained_70_packed_all_samples=all(p['tg'][1] >= 70 for p in pairs), adopted=False)


def experiment():
    old = prior.experiment()
    ctx = primary.experiment()
    verify = ctx.current
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.baseline, ctx.command, ctx.routes, ctx.protocol = baseline, prior.command, routes, PLAN
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = prior.read_suite, decision

    def environment(row, plan):
        values = old.environment(row, dict(plan, arm='direct'))
        require(admission.FLAG not in values and values[build.timing.SELECTOR] == '0',
                'only the packed selector may change in the direct-reader configuration')
        return dict(values, **{admission.FLAG: str(int(plan['arm'] == 'packed'))})

    def pins(revision):
        values = old.pins(revision)
        require(all(values.get(k) == v for k, v in reference()['sources'].items()),
                'the measured sustained workload or transitive runner changed')
        for name in (THIS, admission.THIS, build.THIS, build.retained.THIS):
            require((bank.P / name).read_bytes() == validation.git('show', f'{revision}:{name}'),
                    'commit the exact model timing controller: ' + name)
            values[name] = bank.sha(bank.P / name)
        return values

    def current(row):
        qualified = verify(row)
        original = reference()
        donor = original['plans'][0]
        old_env = old.environment(original, donor)
        require(bank.signature(old_env) == donor['environment_sha256'], 'the measured direct environment changed')
        for plan in row['plans']:
            command = [arg.replace(donor['root'], plan['root']) for arg in donor['command']]
            command[command.index('--port') + 1] = str(plan['port'])
            env = environment(row, plan)
            require(env.pop(admission.FLAG) == str(int(plan['arm'] == 'packed'))
                    and env == {k: v.replace(donor['root'], plan['root']) for k, v in old_env.items()}
                    and command == plan['command']
                    and old.configuration(dict(original, binary=row['binary']), plan) == ctx.configuration(row, plan),
                    'the exact direct benchmark changed beyond its executable and the packed switch')
        return qualified

    ctx.environment, ctx.pins, ctx.current = environment, pins, current
    return ctx


if __name__ == '__main__':
    primary.clock.main(experiment())
