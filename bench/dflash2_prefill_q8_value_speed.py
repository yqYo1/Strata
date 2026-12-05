"""Compare Q8 value scratch capacity through the ordinary DFlash2 server."""

import hashlib
import json
from pathlib import Path
import re
from statistics import median
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
import dflash2_prefill_owned_kv_stage_speed as owned
import dflash2_prefill_q8_value_check as checks
from prefill_workspace_admission import records
import strata_bench as bench
import strata_tokenizer
from serve.frontend import ChatTemplate, openai_to_messages
from serve.server import MockEngine, Service


bank, basis, require = owned.bank, owned.basis, owned.require
legacy, clock = owned.sweep, owned.control.clock
KEY = 'dflash2_prefill_q8_value_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
PRIOR = 'ff98319db20c1c05f1c71d348d1243921782de4e'
PRIOR_KEY = 'dflash2_prefill_qsa_groups_speed_v1'
SELECTOR = 'STRATA_SYCL_PREFILL_QSA_Q8_VALUE'
ORDER = ('padded', 'compact', 'compact', 'padded', 'padded', 'compact')
READ, CUT, CHUNK = 233600, 131072, 8192
RUNS = 3
WORKLOAD = 'dflash2_prefill_q8_value_233600_v1'
TOKENIZER_NAMES = {'vocab.json', 'merges.txt', 'token_type.json', 'tokenizer.json', 'chat_template.jinja'}
PLAN = dict(
    order=list(ORDER), read=READ, context=262144, requests_per_process=RUNS,
    extent={'padded': [[0, READ - 1]], 'compact': [[0, CUT], [CUT, READ - 1 - CUT]]},
    scope='Same native image and Q8 V kernel with standard warmups. Change only expanded V scratch allocation. '
          'Measure the capacity crossover and its net latency, including repeated stages after the cut.',
    acceptance='Require padded ordinary fallback and compact two-pass device residency on each request. '
               'Verify frozen wires, all twelve QSA layers in each pass, allocation limits, DFlash2 ingest and '
               'unchanged decode placement. Report first use separately. Advance speed only if all three '
               'subsequent prefill medians improve and median paired subsequent TTFT does not increase. '
               'Report the 1000 PP threshold separately.',
    stop='Stop on the first unexpected route, frozen input or provider change, ownership failure or Xe fault. '
         'Keep every eligible sample. Numerical, full context, STOP, live RESTORE, task and sustained decode '
         'qualification are separate from this capacity screen.')


def environment(row, plan):
    env = owned.environment(legacy, row, dict(plan, arm='borrow'))
    require(SELECTOR not in env and 'STRATA_SYCL_PREFILL_QSA_AOT' not in env
            and env['STRATA_SYCL_PREFILL_QSA_MATH'] == 'bf16-prefix-ordered-exp',
            'require the pinned ordered-exp JIT route')
    return dict(env, **{SELECTOR: plan['arm']})


def baseline(*, historical=False):
    native, reference = checks.basis(historical=historical)
    same_build = basis.validation.committed(bank.RESULT, (checks.KEY,))
    require(same_build['passed'] and same_build['complete'] and same_build['ownership_closed']
            and same_build['plan'] == checks.plan(native, reference, same_build['plan']['controller_commit'],
                                                  historical=historical)
            and tuple(result['stage'] for result in same_build['results']) == checks.ORDER
            and all(result['passed'] and result['ownership_closed'] and not result.get('fresh_faults')
                    for result in same_build['results']), 'require exact-build layout and capacity checks')
    prior = bank.previous.read(bank.B / PRIOR_KEY.replace('_', '-') / 'record.json')
    original = bank.previous.historic(PRIOR, PRIOR_KEY)
    require(legacy.closed(prior) and basis.compact(prior) == original,
            'recover the original matched serving configuration')
    previous = prior['plans'][0]
    env = owned.environment(legacy, prior, dict(previous, arm='borrow'))
    env['STRATA_SYCL_PREFILL_QSA_GROUPED_IDS'] = '0'
    require(previous['arm'] == 'explicit' and bank.signature(env) == previous['environment_sha256']
            and prior['driver'] == native['driver']
            and bank.sha(bank.P / 'data/expert-profile.bin') == prior['sources']['data/expert-profile.bin']
            and all(bank.sha(p) == sha for p, sha in prior['dflash2_assets'].items()),
            'historical explicit launch, weights or Arc stack changed')
    basis.comparison.shared.models.model_pins(prior['configuration'], prior['model_assets'], full=False)
    retained = ('boot', 'driver', 'runtime_manifest', 'native_validation_probe', 'model_assets',
                'dflash2_assets', 'environment_template', 'python_selected', 'ordinary_control',
                'configuration', 'template', 'python_contract', 'validated_dflash2_args')
    return dict({k: prior[k] for k in retained}, binary=native['binaries']['strata'],
                native_source_commit=native['native_source_commit'],
                native_build_sha256=same_build['plan']['native_build_sha256'],
                same_build_checks_sha256=bank.signature(same_build), configuration_evidence=PRIOR)


def wire_hashes(assets):
    # Use the production tokenizer and the same render path as the count endpoint.
    files = {Path(path): record['sha256'] for path, record in assets.items() if '/tokenizer/' in path}
    require(len(files) == len(TOKENIZER_NAMES) and {p.name for p in files} == TOKENIZER_NAMES
            and all(bank.sha(p) == sha for p, sha in files.items()), 'pinned tokenizer files differ')
    folder, = {path.parent for path in files}
    vocab = json.loads((folder / 'vocab.json').read_text())
    tokens = [None] * len(vocab)
    for piece, index in vocab.items():
        tokens[index] = piece
    tok = strata_tokenizer.Tokenizer(tokens, (folder / 'merges.txt').read_text().split('\n'),
                                     json.loads((folder / 'token_type.json').read_text()))
    service = Service(MockEngine(tok, 'q8-capacity', max_context=262144), tok,
                      ChatTemplate(folder / 'chat_template.jinja'))
    suite = bench.Suite('', '', 262144, RUNS, True, prefill_only=True, prefill_exact_tokens=READ,
                        standard_warmup=True, workload_id=WORKLOAD)

    def count(messages, _timeout):
        body = bench.chat_body(messages, bench.LONG_MAX_TOKENS, True)
        normalized, tools, kwargs = openai_to_messages(service.with_shared(body, 'openai'))
        return len(service.encode_prompt(normalized, tools, kwargs, store=False))

    hashes = []
    for run in range(RUNS):
        messages, _ = bench.prefill_scaling.exact_prompt(suite, run, count)
        body = json.dumps(bench.chat_body(messages, bench.LONG_MAX_TOKENS, True)).encode()
        hashes.append(hashlib.sha256(body).hexdigest())
    require(len(set(hashes)) == RUNS and all(bank.sha(p) == sha for p, sha in files.items()),
            'need distinct committed exact-count wires')
    return hashes


def command(plan):
    argv = legacy.command(plan)
    argv[argv.index('--prefill-exact-tokens') + 1] = str(READ)
    argv[argv.index('--workload-id') + 1] = WORKLOAD
    return [*argv, '--standard-warmup']


def request_route(text, plan):
    arm = plan['arm']
    compact = arm == 'compact'
    cell_bytes = 1032 if compact else 2056
    extents = PLAN['extent'][arm]
    admission, = records(text, 'strata prefill Q8 V pair: ')
    def prefix(end):
        return ((end + 3) // 4 * 4) * cell_bytes

    require(admission['storage'] == arm and int(admission['admitted']) == compact
            and int(admission['free']) > 0 and int(admission['max_alloc']) > 0
            and int(admission['prefix_first']) == prefix(CUT)
            and int(admission['prefix_second']) == prefix(READ - 1),
            'observed Q8 capacity does not cross the two-pass admission threshold')
    owners = records(text, 'strata prefill Q8 V owner: ')
    dispatch = records(text, 'strata prefill Q8 V dispatch: ')
    expected = [(layer, start, rows, (rows + CHUNK - 1) // CHUNK)
                for start, rows in extents for layer in range(3, 48, 4)]
    require([tuple(int(entry[k]) for k in ('layer', 'start', 'rows', 'chunks'))
             for entry in dispatch] == expected, 'direct Q8 reader did not cover every QSA row')
    _, *frames = re.split(r'(?m)(?=^strata MoE split admission:)', text)
    passes = []
    for frame, owner, (start, rows) in zip(frames, owners, extents, strict=True):
        split, = records(frame, 'strata MoE split admission: ')
        workspace, = records(frame, 'strata MoE long workspace: ')
        layout, = records(frame, 'strata prefill: layer-major candidate, ')
        require(owner['storage'] == arm
                and [int(owner[k]) for k in ('start', 'rows', 'prefix_bytes', 'overlay')]
                    == [start, rows, prefix(start + rows), int(compact)]
                and 0 < int(owner['prefix_bytes']) <= min(int(owner['free']), int(owner['max_alloc']))
                and split['decode_changed'] == '0' and int(split['active']) == compact
                and int(split['rows']) == int(layout['tokens']) == rows and int(layout['chunk']) == CHUNK
                and workspace['requested_window'] == '16'
                and workspace['effective_window'] == ('16' if compact else '10')
                and workspace['admission'] == ('admitted' if compact else 'ordinary_fallback')
                and workspace['decode_changed'] == '0',
                'different pass ownership, allocation or decode layout')
        if compact:
            guards, = records(frame, 'strata MoE long workspace complete: ')
            require(int(layout['residual_gpu_rows']) == rows and layout['residual_host'] == '0'
                    and int(split['tail_payload_bytes']) >= int(owner['prefix_bytes'])
                    and guards['guards'] == '3_checked' and guards['final_drain'] == 'checked'
                    and guards['decode_changed'] == '0', 'compact alias did not close a resident pass')
        passes.append(dict(owner=owner, window=int(workspace['effective_window']),
                           residual_gpu_rows=int(layout['residual_gpu_rows']),
                           residual_host_bytes=int(layout['residual_host']), kv=legacy.clean_kv(frame, start, rows),
                           uploads=records(frame, 'strata MoE expert bank complete: ')))
    request = list(map(int, legacy.capacity.one(text, clock.footer.HEADER, 'native request footer')))
    copies = list(map(int, legacy.capacity.one(text, clock.footer.COPY, 'decode expert footer')))
    tap, = records(text, 'strata DFlash2: eager, ')
    require(text.count('strata prefill heads: target detached ') == 1
            and request[:3] == [READ, 0, READ] and copies[:6] == [0] * 6 and 0 < copies[6] <= copies[7]
            and tap['prompt_tail_rows'] == '2046' and tap['cold_prefix'] == '0'
            and int(tap['vram_bytes']) > 0, 'request, head retirement or DFlash2 handoff changed')
    return dict(admission=admission, passes=passes, checked_qsa_rows=12 * (READ - 1),
                native_request=request, decode_cpu=copies[6:], drafter_bytes=int(tap['vram_bytes']))


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER and all(p['passed'] for p in processes)
            and len({(p['native_identity']['pid'], p['native_identity']['start_ticks'])
                     for p in processes}) == len(ORDER), 'require six independent successful processes')
    times = []
    for process in processes:
        first, *warm = process['samples']
        times.append(dict(first_prefill=first['prompt_ms'], first_ttft=first['ttft_s'],
                          subsequent_prefill=median(s['prompt_ms'] for s in warm),
                          subsequent_ttft=median(s['ttft_s'] for s in warm)))
    pairs = []
    for i, (first, second) in enumerate(zip(times[::2], times[1::2], strict=True)):
        padded, compact = (second, first) if ORDER[2 * i] == 'compact' else (first, second)
        pairs.append({k: compact[k] / padded[k] for k in padded})
    warm_pp = [1000 * READ / t['subsequent_prefill'] for t in times]
    return dict(capacity_crossover=True, process_times=times, compact_over_padded=pairs, warm_pp=warm_pp,
                compact_all_warm_medians_1000=all(t >= 1000 for t, arm in zip(warm_pp, ORDER) if arm == 'compact'),
                prefill_screen_passed=all(p['subsequent_prefill'] < 1 for p in pairs)
                    and median(p['subsequent_ttft'] for p in pairs) <= 1,
                adopted=False)


def experiment(*, preparing, decorate_policy=None):
    ctx = clock.experiment()
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.protocol = PLAN
    ctx.configuration, ctx.environment, ctx.command = legacy.configuration, environment, command
    ctx.pins = legacy.sweep.adapters.pin_reader(owned.experiment().pins, (
        THIS, checks.THIS, checks.build.THIS, 'tools/strata_tokenizer.py'))
    save_state, check_current = ctx.save, ctx.current

    def model_baseline():
        row = baseline()
        if preparing:
            row['request_hashes'] = {str(READ): wire_hashes(row['model_assets'])}
        return row

    def save(row):
        if row['stage'] == 'prepared':
            for plan in row['plans']:
                plan.update(read=READ, heads=1)
        save_state(row)

    def current(row):
        layouts = []
        for plan in row['plans']:
            require((plan['read'], plan['heads']) == (READ, 1), 'frozen extent changed')
            env = environment(row, plan)
            require(env.pop(SELECTOR) == plan['arm'], 'storage selection changed')
            values = dict(environment=env, configuration=legacy.configuration(row, plan))
            layouts.append(json.dumps(values, sort_keys=True).replace(plan['root'], '<process>'))
        wires = row['request_hashes'][str(READ)]
        require(len(wires) == len(set(wires)) == RUNS and all(re.fullmatch('[0-9a-f]{64}', w) for w in wires)
                and len(set(layouts)) == 1, 'another launch input or the frozen wires changed')
        return check_current(row)

    def run(index):
        runner = basis.core.source.device.load_module('model_q8_value_speed', basis.comparison.__file__)
        row = bank.previous.read(ROOT / 'record.json')
        plan = row['plans'][index]
        root = Path(plan['root'])
        models = runner.shared.models
        runner.shared = SimpleNamespace(**vars(runner.shared))
        runner.fingerprint = bank.signature

        def model_pins(config, assets, full=False):
            models.model_pins(row['configuration'], assets, full=full)
            for flag in ('--draft-model', '--mtp-draft-vocab'):
                path = config['args'][config['args'].index(flag) + 1]
                require(bank.sha(path) == row['dflash2_assets'][path], 'actual DFlash2 asset changed')

        def observe(outcome, request, stage, _timestamp):
            if stage == 'begin':
                legacy.check_pending_wire(root, request, row['request_hashes'][str(READ)][request])
                if request == 0:
                    owned.before_timing(outcome, row, plan)
                outcome['request_bodies_checked_before_submit'] = request + 1

        def after_execution(outcome, _row, _plan):
            require(outcome['clean_speed']
                    and outcome['request_routes_checked_before_continue'] == RUNS
                    and outcome['request_bodies_checked_before_submit'] == RUNS,
                    'every timed request must pass the frozen wire and route checks')
            for route, sample in zip(outcome['routes'], outcome['samples'], strict=True):
                require(route['native_request'] == [READ, 0, READ, sample['generated_tokens'],
                                                     sample['drafts_accepted'], sample['drafts_offered']],
                        'native and client DFlash2 counts differ')
            outcome['arm'] = plan['arm']

        def validate(text, _plan):
            require(text.count('strata native head DPAS: ready=1 columns=4 layout=canonical') == 1
                    and not re.search(r'(?m)^strata mtp: .*loaded|strata loan audit:|strata DFlash2 tap payload:', text),
                    'unexpected decode head, MTP layer or observer')

        runner.shared.models = SimpleNamespace(model_pins=model_pins)
        policy = SimpleNamespace(ROOT=ROOT, ORDER=[(READ, 1)] * len(ORDER), RUNS=RUNS,
                                 current=current, native_context=lambda r, _: r, environment=environment, save=save,
                                 request_route=request_route, observe_gate=observe, after_execution=after_execution,
                                 validate_model_text=validate, decision=decision)
        if decorate_policy is not None:
            policy = decorate_policy(policy, row, plan)
        runner.run(index, policy)

    ctx.baseline, ctx.current, ctx.save, ctx.run = model_baseline, current, save, run
    return ctx


if __name__ == '__main__':
    clock.main(experiment(preparing=sys.argv[1:] == ['prepare']))
