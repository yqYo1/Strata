"""Measure first-use and warmed latency of the isolated B570 QSA image."""

import fcntl
import os
import socket
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import dflash2_prefill_module_model as reference
import dflash2_qsa_prefix_aot_build as build
import dflash2_qsa_prefix_aot_fixture as checked

wait, bank, basis, require = reference.wait, reference.bank, reference.basis, reference.require
READ, RUNS = reference.READ, reference.RUNS
MIN_PROMPT_MS = 10_000
KEY = 'dflash2_qsa_prefix_aot_speed_v2'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
SUPERVISOR = 'tools/sycl/engine_once.py'
ORDER = ('control', 'aot', 'aot', 'control', 'control', 'aot')
HEADS = wait.speed.HEADS
BUDGET = dict(reference.BUDGET, file_cap=64 << 20, total_cap=160 << 20)
PAIRED_ENV_SELECTOR = None
environment, request_route = wait.curve.environment, wait.curve.route
benchmark_command = reference.command
PLAN = {
    'order': list(ORDER), 'read': READ, 'requests_per_process': RUNS,
    'work': 'Same fresh 118785-token bench.sh requests, DFlash2 spec4, mode16 and 24 thinking-on outputs. '
            'Hold model, effective args, routes, safety settings and work fixed. Use independent empty caches. '
            'Charge the entire launch to first output in addition to client TTFT and prompt latency.',
    'scope': 'Change only the pinned native image. Close on the first runtime, route, source, owner or work failure. '
             'Component and performance checks are separate from physical context, RESTORE and sustained decode.',
    'decision': 'Require two of three gains and geometric mean below one for first PP time, TTFT and launch-to-output. '
                'For each subsequent clock require geometric mean <=1.01 and every ratio <=1.03. '
                'Record first-use and subsequent 1000 tok/s crossings independently. No adoption from this screen.',
}


def baseline():
    row = wait.baseline()
    candidate = bank.previous.read(build.ROOT / 'record.json')
    require(build.retained.closed(candidate, 'built'), 'the candidate must be coherently built')
    build.check(candidate)
    fixture = bank.previous.read(checked.ROOT / 'record.json')
    tested = checked.probe.validation.committed(checked.probe.pti.RESULT, (checked.KEY,))
    require(checked.probe.compact(fixture) == tested and build.retained.closed(fixture, 'closed'),
            'the candidate must pass the committed bounded Arc check')
    outcome, = fixture['outcomes']
    fixture_binary = candidate['binaries'][checked.TARGET]
    candidate_hash = bank.signature(build.builder.compact(candidate))
    require(fixture['build_sha256'] == candidate_hash and fixture['fixture'] == fixture_binary
            and fixture['native_source_commit'] == candidate['native_source_commit']
            and fixture['reference_build_sha256'] == row['native_build_sha256']
            and candidate['base_binary'] == row['binary'] and candidate['base_build_sha256'] == row['native_build_sha256']
            and outcome['coverage']['exact_FP32_state'] and outcome['coverage']['exact_prefix33_bits']
            and outcome['passed'] and not outcome['fresh_faults']
            and all(formats == ['native'] for formats in outcome['trace']['formats'].values())
            and all(fixture[k] == row[k] for k in ('boot', 'driver', 'runtime_manifest', 'native_validation_probe')),
            'the fixture, measured attribution or candidate image differs')
    identities = ('binary', 'native_source_commit', 'native_build_sha256')
    native = {k: row[k] for k in identities}
    aot = {'binary': candidate['binaries']['strata'], 'native_source_commit': candidate['native_source_commit'],
               'native_build_sha256': candidate_hash}
    return dict(row, arms={'control': native, 'aot': aot}, fixture_sha256=bank.signature(tested),
                request_hashes={str(READ): row['request_hashes'][str(READ)][:RUNS]},
                frozen_prefill_work=row['frozen_prefill_work'][:RUNS])


def native_context(row, case):
    image = row['arms'][ORDER[case['index']]]
    require(case['kernel'] == ORDER[case['index']] and case['binary'] == image['binary'], 'native dispatch differs')
    return dict(image, native_validation_probe=row['native_validation_probe'], boot=row['boot'])


def inputs(row, case):
    native = native_context(row, case)
    config = wait.speed.generation.configuration(row, case)
    require(config['exe'] == str(bank.P / SUPERVISOR), 'the frontend must use the common native supervisor')
    return {'config.json': config,
            'plan.json': {k: native[k] for k in ('binary', 'native_validation_probe')}}


def save(row):
    bank.stage.write(ROOT / 'record.json', row)
    results = bank.previous.read(bank.RESULT)
    results[KEY] = basis.compact(row)
    bank.stage.write(bank.RESULT, results)


def pins(revision):
    source = wait.experiment()
    source.extra_sources = (THIS, build.THIS, checked.THIS, reference.THIS, checked.probe.THIS, SUPERVISOR)
    return source.pins(revision)


def prepare():
    require(not ROOT.exists() and KEY not in basis.validation.committed(bank.RESULT), 'fresh AOT comparison only')
    revision = basis.validation.git('rev-parse', 'HEAD').decode().strip()
    row = dict(baseline(), stage='prepared', source_commit=revision, sources=pins(revision),
               host_passed=False, ownership_closed=True, active=False, passed=False, complete=False,
               plans=[], processes=[], budgets=BUDGET, plan=PLAN)
    for i, arm in enumerate(ORDER):
        root = ROOT / str(i)
        for name in ('tmp', 'cache'):
            (root / name).mkdir(mode=0o700, parents=True)
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            port = listener.getsockname()[1]
        case = {'index': i, 'arm': arm, 'kernel': arm, 'read': READ, 'heads': HEADS, 'kv_arm': 'retain',
                    'root': str(root), 'port': port, 'binary': row['arms'][arm]['binary']}
        files = inputs(row, case)
        for name, value in files.items():
            bank.stage.write(root / name, value)
        case.update(command=benchmark_command(case), generated={n: bank.sha(root / n) for n in files},
                    environment_sha256=bank.signature(environment(row, case)))
        row['plans'].append(case)
    save(row)


def current(row):
    expected = baseline()
    require(basis.compact(row) == basis.validation.committed(bank.RESULT, (KEY,))
            and all(row[k] == v for k, v in expected.items()) and row['sources'] == pins(row['source_commit'])
            and row['plan'] == PLAN and row['budgets'] == BUDGET, 'frozen AOT campaign or evidence changed')
    normalized = []
    for index, (case, arm) in enumerate(zip(row['plans'], ORDER, strict=True)):
        root = ROOT / str(index)
        require((case['index'], case['arm'], case['kernel'], case['read'], case['heads'], case['kv_arm'], case['root'])
                == (index, arm, arm, READ, HEADS, 'retain', str(root)), 'unexpected frozen schedule')
        files = inputs(row, case)
        env = environment(row, case)
        require(case['command'] == benchmark_command(case)
                and case['environment_sha256'] == bank.signature(env)
                and files.keys() == case['generated'].keys()
                and all(bank.previous.read(root / n) == value and bank.sha(root / n) == case['generated'][n]
                        for n, value in files.items()), 'actual launch, generated files or environment differ')
        shared_env = {k: v.replace(str(root), '<process>') for k, v in env.items() if k != PAIRED_ENV_SELECTOR}
        normalized.append((dict(files['config.json'], log='<process>'), shared_env))
    require(all(v == normalized[0] for v in normalized), 'configuration differs beyond the declared comparison')
    contract, manifest = basis.core.frontend.python_manifest()
    require(contract == row['python_contract'] and manifest['selected'] == row['python_selected'],
            'the Python providers changed')
    return bank.previous.read(Path(row['runtime_manifest']['path'])), manifest


def observe_lifetime(outcome, stage, _):
    if stage == 'begin':
        outcome['benchmark_launch_monotonic_ns'] = time.monotonic_ns()


def observe_gate(outcome, request, stage, _):
    if request == 0 and stage == 'begin':
        owner = outcome['native_identity']
        namespace = os.readlink('/proc/self/ns/time')
        require(all(os.readlink(f'/proc/{owner[k]}/ns/time') == namespace for k in ('pid', 'sid')),
                'client and native time namespaces differ')


def prefill_work(frame):
    value = wait.comparable_work(frame)
    return dict(value, native_request=value['native_request'][:4])


def after_execution(outcome, row, case):
    require(outcome['clean_speed'] and outcome['request_routes_checked_before_continue'] == RUNS
            and [prefill_work(frame) for frame in outcome['routes']]
            == [prefill_work(frame) for frame in row['frozen_prefill_work']],
            'measured prefill and fixed short generation work differ')
    require(all(route['native_request'][4:] == [sample['drafts_accepted'], sample['drafts_offered']]
                for route, sample in zip(outcome['routes'], outcome['samples'], strict=True)),
            'native and client draft accounting differs')
    result, = (Path(case['root']) / 'bench').glob('*/results.json')
    first = bank.previous.read(result)['results']['prefill_only']['requests'][0]
    interval = first['client_interval']
    launch = outcome['benchmark_launch_monotonic_ns']
    start, output = interval['request_begin_monotonic_ns'], interval['first_output_monotonic_ns']
    require(first['request_sha256'] == outcome['samples'][0]['request_sha256']
            and 0 < launch < start < output <= interval['request_end_monotonic_ns']
            and abs((output - start) / 1e9 - first['ttft_s']) <= .002, 'the first client clock differs')
    outcome.update(arm=case['arm'], launch_to_first_output_s=(output - launch) / 1e9)


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER and
            len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(ORDER)
            and all(p['complete'] and p['passed'] and p['clean_speed'] and p['ownership_closed']
                    and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in processes),
            'require six independent closed clean processes')
    pairs = []
    for a, b in zip(processes[::2], processes[1::2], strict=True):
        old, new = (a, b) if a['arm'] == 'control' else (b, a)
        pair = {'launch_to_output': new['launch_to_first_output_s'] / old['launch_to_first_output_s']}
        for i, label in enumerate(('first', 'subsequent')):
            for key in ('prompt_ms', 'ttft_s'):
                pair[f'{label}_{key}'] = new['samples'][i][key] / old['samples'][i][key]
        pairs.append(pair)
    ratios = {name: [p[name] for p in pairs] for name in pairs[0]}
    means = {name: statistics.geometric_mean(values) for name, values in ratios.items()}
    first = all(means[name] < 1 and sum(v < 1 for v in ratios[name]) >= 2
                for name in ('first_prompt_ms', 'first_ttft_s', 'launch_to_output'))
    subsequent = all(means[name] <= 1.01 and max(ratios[name]) <= 1.03
                     for name in ('subsequent_prompt_ms', 'subsequent_ttft_s'))
    return {'pairs': pairs, 'geomean': means, 'first_use_gain': first, 'subsequent_preserved': subsequent,
                'candidate_eligible': first and subsequent,
                'rates_at_least_1000': {arm: [[s['actual_read_tokens'] * 1000 / s['prompt_ms'] >= 1000
                                           for s in p['samples']] for p in processes if p['arm'] == arm]
                                     for arm in ('control', 'aot')}, 'adopted': False}


def run(index):
    row = bank.previous.read(ROOT / 'record.json')
    runner = basis.core.source.device.load_module('primary_qsa_aot_clean', basis.comparison.__file__)
    original = runner.shared.models.model_pins
    runner.shared = SimpleNamespace(**vars(runner.shared))
    runner.fingerprint = bank.signature

    def model_pins(_config, assets, full=False):
        original(row['configuration'], assets, full=full)
        for path, digest in row['dflash2_assets'].items():
            require(bank.sha(path) == digest, 'the pinned DFlash2 assets changed')

    def validate(text, _):
        require(text.count('strata native head DPAS: ready=1 columns=4 layout=canonical') == 1
                and not any(line.startswith(wait.OBSERVER_PREFIXES) for line in text.splitlines())
                and 'strata DFlash2 tap payload:' not in text and 'strata loan audit:' not in text
                and not any(s.startswith('strata mtp: ') and 'loaded' in s for s in text.splitlines()),
                'unexpected native head, MTP layer or observer')

    runner.shared.models = SimpleNamespace(model_pins=model_pins)
    runner.run(index, SimpleNamespace(ROOT=ROOT, ORDER=[(READ, HEADS)] * len(ORDER), RUNS=RUNS,
        MIN_PROMPT_MS=MIN_PROMPT_MS,
        current=current, native_context=native_context, environment=environment, save=save,
        request_route=request_route, validate_model_text=validate, after_execution=after_execution,
        observe_lifetime=observe_lifetime, observe_gate=observe_gate, decision=decision))


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON and
            action in ('prepare', 'host', *map(str, range(len(ORDER)))), 'use pinned Python and a planned stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build.builder.guards.no_model_owners([])
        if action == 'prepare':
            prepare()
        elif action == 'host':
            basis.comparison.host(SimpleNamespace(ROOT=ROOT, current=current, save=save,
                                                 environment=environment))
        else:
            run(int(action))
