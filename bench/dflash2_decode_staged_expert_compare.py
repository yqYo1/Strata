"""Compare one staged expert through the production width-four decode dependency."""

from pathlib import Path
import re
import statistics
import sys

sys.dont_write_bytecode = True
import dflash2_decode_staged_expert_check as fixture
import dflash2_prefill_dual_aot_continuation as prior
import decode_segment_envelopes as clocks
from cpu_work_census import manifest_formats


build, primary = fixture.build, prior.primary
bank, validation, require = build.bank, build.validation, build.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_staged_expert_compare_v1'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('reference', 'staged', 'staged', 'reference')
WORKLOAD, NATIVE_REQUEST, LAYER = 'regular-code', 5, 17
STAGED_BYTES = 2_329_600
EXPERT_LAYOUT = 'tests/data/native_experts/iq3_s.txt'
SELECTOR = 'STRATA_SYCL_DECODE_STAGE_EXPERT_LAYER'
CLOCK = 'STRATA_SYCL_DECODE_SEGMENT_CLOCK_REQUEST'
CLOCK_LAYER = 'STRATA_SYCL_DECODE_EXPERT_CLOCK_LAYER'
PLAN = dict(order=list(ORDER), workload=WORKLOAD, target_layer=LAYER, request=NATIVE_REQUEST,
            scope='96K code with thinking and the original four warm-ups. Keep the JIT prefill image, '
                  'Arena-copy support, inline verifier and width-four wall probes in both arms.',
            comparison='Compare the existing zero-copy route with one staged miss on layer 17. '
                       'Retain all four sampled windows. A window counts toward the stage decision when position '
                       'and routing fingerprint match, the candidate actually copies one expert, and the '
                       'reference resident graph was already complete at CPU-pool return. Record host copy '
                       'submission inside the callback and copy retirement after it as separate clocks.',
            gate='Require at least two such windows in each of the two independent pairs. Both median '
                 'candidate/reference joined-layer times must be below one. Preserve the speed and '
                 'output observations without using them as sustained model qualification.',
            stop='Stop on uncommitted inputs, unexpected route, runtime errors, GPU faults, ownership, '
                 'count-preflight or incomplete output. A failed timing gate is a closed result.')


def baseline():
    ref = prior.closed_jit_baseline()
    native = bank.previous.read(build.ROOT / 'record.json')
    require(build.legacy.retained.closed(native, 'built'), 'finish the same-image staging build')
    build.check(native)
    proof = validation.committed(bank.RESULT, (fixture.KEY,))
    identity = bank.signature(build.builder.compact(native))
    require(build.legacy.retained.closed(proof, 'closed') and proof['outcome']['cases'] == len(fixture.CASES)
            and proof['outcome']['fresh_faults'] == [] and proof['outcome']['native_exit_code'] == 0
            and proof['binary'] == native['binaries'][build.FIXTURE] and proof['build_sha256'] == identity
            and all(proof[k] == ref[k] for k in ('runtime_manifest', 'native_validation_probe', 'driver', 'boot'))
            and native['base_binary'] == ref['binary'] and native['base_build_sha256'] == ref['native_build_sha256'],
            'require the closed sparse-tail check on the same staging image and measured runtime')
    args = ref['validated_dflash2_args']
    for name, value in (('--pcie-frac', '0'), ('--spec', '4')):
        require(args.count(name) == 1 and args[args.index(name) + 1] == value, 'unexpected verifier argument ' + name)
    require('--no-spec-split' in args, 'require an unsplit verifier')
    layout = bank.P / EXPERT_LAYOUT
    pack_layout = Path(args[args.index('--pack') + 1]) / 'native_experts.txt'
    require(pack_layout.read_bytes() == layout.read_bytes()
            and manifest_formats(layout)[LAYER] == (21, 20, STAGED_BYTES), 'the staged expert representation changed')
    return dict(ref, binary=native['binaries']['strata'], native_source_commit=native['native_source_commit'],
                native_build_sha256=identity, staged_expert_safety_sha256=bank.signature(proof),
                request_identities={WORKLOAD: ref['request_identities'][WORKLOAD]})


def routes(text, samples, arm):
    stage = arm == 'staged'
    choices = re.findall(r'^strata verify: single staged decode expert layer=(\d+)$', text, re.M)
    require(choices == ([str(LAYER)] if stage else [])
            and 'strata verify: ordinary-Arena copy enabled mode=0 ' in text
            and text.count('strata native head DPAS: ready=1 columns=4 layout=canonical') == 1
            and not re.search(r'(?m)^strata mtp: .+loaded', text)
            and not any(prefix in text for prefix in ('early PCIe expert graph enabled', 'strata trace:',
                                                       'strata decode segment: ', 'strata decode timing:')),
            'unexpected staging, prefill or trace settings')
    prior.jit_profile(text, bank.previous.read(ROOT / 'record.json')['expert_ranking'])
    headers = list(re.finditer(primary.footer.HEADER, text, re.M))
    footers = list(re.finditer(primary.footer.COPY, text, re.M))
    require(len(headers) == len(footers) == len(samples) == NATIVE_REQUEST
            and tuple(sample.get('workload') for sample in samples) == (None,) * 4 + (WORKLOAD,),
            'require the four warm-ups and one long request')
    for i, (header, copy, sample) in enumerate(zip(headers, footers, samples, strict=True)):
        limit = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        fields = ('prompt_tokens', 'reused_tokens', 'read_tokens', 'generated_tokens', 'drafts_accepted', 'drafts_offered')
        require(header.end() <= copy.start() < limit
                and tuple(map(int, header.groups())) == tuple(sample[k] for k in fields),
                'native and client request evidence differs')
        submitted, sent, completed, received, host, staged, cpu, entries = map(int, copy.groups())
        require(submitted == completed == host == staged and sent == received == submitted * STAGED_BYTES
                and (stage or not submitted) and 0 < cpu <= entries, 'staged copy or CPU work did not reconcile')

    frame = text[headers[-2].end():headers[-1].start()]
    sample = samples[-1]
    require(sample['read_tokens'] == 96_204 and sample['reused_tokens'] == 0 and sample['generated_tokens'] >= 1024,
            'require the whole fresh 96K input and a sustained generation')
    observed = frame.splitlines()
    walls = clocks.checked_window_walls(observed, NATIVE_REQUEST, False, 4)
    layers = clocks.expert_layer_samples(observed, NATIVE_REQUEST, LAYER, walls)
    require(all(s['copied_bytes'] in ((0, STAGED_BYTES) if stage else (0,)) for s in layers),
            'unexpected copies in the sampled layer')
    prior.timing.check_image(frame, 'control', 1)
    return {WORKLOAD: dict(primary.long_route(frame, sample['read_tokens']),
                           expert_layer=layers,
                           expert_work=dict(zip(primary.footer.COPY_KEYS, map(int, footers[-1].groups()), strict=True)))}


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(ORDER)
            and all(p['passed'] and p['complete'] and p['ownership_closed'] and p['native_exit_code'] == 0
                    and not p['fresh_faults'] for p in processes), 'require four independent closed processes')
    pairs = []
    for control, staged in ((processes[0], processes[1]), (processes[3], processes[2])):
        left, right = (p['routes'][WORKLOAD] for p in (control, staged))
        work = ('residual_gpu_rows', 'direct_pieces', 'kv', 'bank_h2d_requested_bytes')
        prefill_matches = all(left[k] == right[k] for k in work)
        windows = []
        for a, b in zip(left['expert_layer'], right['expert_layer'], strict=True):
            same_route = (a['pos'], a['route_fingerprint']) == (b['pos'], b['route_fingerprint'])
            eligible = (prefill_matches and same_route and b['copied_blobs'] == 1
                        and a['resident_ready_at_pool_return'] == 1)
            windows.append(dict(position=[a['pos'], b['pos']], same_route=same_route, eligible=eligible,
                                joined_ratio=b['ready_to_next_ns'] / a['ready_to_next_ns']))
        ratios = [window['joined_ratio'] for window in windows if window['eligible']]
        median = statistics.median(ratios) if ratios else None
        pairs.append(dict(prefill_matches=prefill_matches, windows=windows, qualifying_windows=len(ratios),
                          median_ratio=median, joined_gain=len(ratios) >= 2 and median < 1))
    return dict(pairs=pairs, eligible_for_long_generation_comparison=all(p['joined_gain'] for p in pairs),
                adopted=False)


def experiment():
    ctx = primary.experiment()
    ctx.KEY, ctx.ROOT, ctx.THIS, ctx.ORDER, ctx.protocol = KEY, ROOT, THIS, ORDER, PLAN
    ctx.budgets = dict(ctx.budgets, wall=1800)
    ctx.baseline, ctx.routes, ctx.evidence_reader.decide = baseline, routes, decision
    old_environment, old_current, old_pins, old_command = ctx.environment, ctx.current, ctx.pins, ctx.command
    ctx.command = lambda plan: [*old_command(plan), '--long-generation-workload', WORKLOAD]

    def environment(row, plan):
        env = old_environment(row, plan)
        require(not any(k in env for k in (SELECTOR, CLOCK, CLOCK_LAYER, prior.timing.PAIRED_ENV_SELECTOR))
                and env.get('STRATA_SYCL_VERIFY_PCIE_EARLY') == '0'
                and env.get('STRATA_SYCL_VERIFY_NATIVE_CAPTURE') == '0', 'a verifier setting or observer differs')
        env.update({'STRATA_SYCL_VERIFY_ARENA_COPY': '1', prior.timing.PAIRED_ENV_SELECTOR: '0',
                    CLOCK: f'wall:{NATIVE_REQUEST}', CLOCK_LAYER: str(LAYER)})
        if plan['arm'] == 'staged':
            env[SELECTOR] = str(LAYER)
        return env

    def current(row):
        envs = [{k: v.replace(p['root'], '<process>') for k, v in environment(row, p).items() if k != SELECTOR}
                for p in row['plans']]
        require(len(envs) == len(ORDER) and all(env == envs[0] for env in envs), 'another native setting changed')
        return old_current(row)

    def pins(revision):
        values = old_pins(revision)
        for path in (THIS, build.THIS, fixture.THIS, prior.THIS, build.GRAPH_READER, EXPERT_LAYOUT,
                     'bench/sycl/decode_segment_clocks.py', 'tools/sycl/cpu_work_census.py'):
            actual = bank.P / path
            require(actual.read_bytes() == validation.git('show', revision + ':' + path),
                    'commit the exact staged comparison input: ' + path)
            values[path] = bank.sha(actual)
        return values

    def read_complete(path, workload_id):
        evidence = primary.continuation.read_complete_suite(path, workload_id, workloads=(WORKLOAD,))
        frozen = bank.previous.read(ROOT / 'record.json')['request_identities']
        require(prior.request_identities(evidence['samples']) == frozen, 'the frozen long input differs')
        return evidence

    ctx.environment, ctx.current, ctx.pins = environment, current, pins
    ctx.evidence_reader.read_complete_suite = read_complete
    return ctx


if __name__ == '__main__':
    primary.clock.main(experiment())
