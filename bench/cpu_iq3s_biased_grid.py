"""Pin and run a CPU-only IQ3_S gate/up component comparison."""

import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import statistics
import sys

sys.dont_write_bytecode = True
P = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P / 'bench/sycl/cpu_roofline'))
import iq3_pair as base


KEY = 'cpu_iq3s_biased_grid_v1'
ROOT = base.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(P).as_posix()
SOURCES = (THIS, 'bench/cpu_iq3s_biased_grid.cpp', 'src/kernels/cpu/iq_single_avx2.cpp',
           'include/strata/kernels/cpu/iq_avx2.hpp', 'include/strata/kernels/cpu/native_expert.hpp',
           'third_party/ggml/ggml-common.h', 'bench/sycl/cpu_roofline/iq3_pair.py',
           'tools/sycl/host_link_inventory.py', 'tools/sycl/measurement_owner.py',
           'tools/sycl/measurement_guards.py', 'AGENTS.md', 'docs/ARTIFACT_RETENTION.md')
ORDER = (0, 1, 1, 0, 0, 1)
FLAGS = ('-O3', '-DNDEBUG', '-std=c++20', '-march=znver3', '-mtune=znver3', '-ffp-contract=off')
TASKSET = '/usr/bin/taskset'
CASES = (6, 32)
MIN_BATCH_SECONDS = 0.100
LIMITS = dict(wall=120, cpu=120, rss_cap=1 << 30, text_cap=2 << 20, file_cap=16 << 20, total_cap=128 << 20)
STATS = re.compile(r'^experts=(\d+) sample=(\d+) seconds=(\d+\.\d+) ns_per_expert=(\d+\.\d+) checksum=(\S+)$')
PLAN = dict(order=list(ORDER),
    scope='Compare the existing IQ3_S AVX2 gate/up pair with 32 KiB of biased signed grids and a per-activation correction. '
          'Use real packed gate and up data, with four deterministic Q8_K inputs at NT1. Build and run CPU only.',
    evidence='Check all outputs bitwise before timing and exercise the signed-byte minimum fallback. Charge '
             'input correction once per pass, reused across six or 32 experts. Use the same pinned CPU, '
             'fixed equal work and five samples per case in six independent paired processes.',
    timing=dict(minimum_batch_seconds=MIN_BATCH_SECONDS, timer_reads=10000, timer_fraction_limit=0.001),
    decision='Each cell advances only if the median time improves in all three pairs. Require matching timed '
             'checksums and budget both clock reads against the fixed batch floor. Keep weight traffic logical. '
             'Production dispatch, other widths and model speed require separate validation.')
need, sha = base.need, base.digest


def asset():
    lines = base.METADATA.read_text().splitlines()
    default = lines[0].split('absolute offsets in ')[1].split(',')[0]
    fields = next(s.split() for s in lines if s and not s.startswith('#') and s.split()[1:3] == ['21', '20'])
    layer, _, _, _, size, gate, up, _ = map(int, fields[:8])
    need(size == 2329600, 'unexpected IQ3_S expert slice')
    shard = base.MODEL / (fields[8] if len(fields) == 9 else default)
    identity = base.identity(shard)
    chunk_bytes = 32 * 704000
    need(min(gate, up) >= 0 and max(gate, up) + chunk_bytes <= identity['bytes'], 'fixture extent')
    digest = hashlib.sha256()
    with shard.open('rb') as stream:
        for offset in (gate, up):
            stream.seek(offset)
            chunk = stream.read(chunk_bytes)
            need(len(chunk) == chunk_bytes, 'short expert fixture')
            digest.update(chunk)
    need(base.identity(shard) == identity, 'fixture changed during the read')
    return dict(layer=layer, identity=identity, gate=gate, up=up, weights_sha256=digest.hexdigest(),
                metadata_sha256=sha(base.METADATA))


def compact(row):
    return dict({k: v for k, v in row.items() if k != 'project_inputs'},
                project_inputs=dict(files=len(row['project_inputs']), sha256=base.fingerprint(row['project_inputs'])))


def committed():
    raw = base.RESULT.read_bytes()
    need(raw == base.git(P, 'show', 'HEAD:' + base.RESULT.relative_to(P).as_posix()), 'commit the exact prior result')
    return json.loads(raw)


def save(row):
    base.write(ROOT / 'record.json', row)
    result = json.loads(base.RESULT.read_text())
    result[KEY] = compact(row)
    base.write(base.RESULT, result)


def build_commands():
    inputs = (P / SOURCES[1], P / SOURCES[2])
    outputs = [ROOT / f'unit{i}.o' for i in range(len(inputs))]
    includes = [f'-I{P / "include"}', f'-I{P / "third_party/ggml"}']
    compiles = [[base.CXX, *FLAGS, *includes, '-MD', '-MF', str(obj.with_suffix('.d')), '-c',
                 str(src), '-o', str(obj)] for src, obj in zip(inputs, outputs, strict=True)]
    return compiles + [[base.CXX, *FLAGS, '-Wl,-t', *map(str, outputs), '-o', str(ROOT / KEY)]]


def prepare():
    need(KEY not in committed() and not ROOT.exists(), 'one fresh biased-grid comparison')
    revision = base.git(P, 'rev-parse', 'HEAD').decode().strip()
    sources = base.pins(P, revision, SOURCES)
    environment = dict(PATH='/usr/bin:/bin', LC_ALL='C', LD_LIBRARY_PATH='/opt/intel/oneapi/compiler/2026.2/lib',
                       TMPDIR=str(ROOT / 'tmp'), XDG_CACHE_HOME=str(ROOT / 'cache'))
    need(sha(base.SDK) == base.SDK_SHA, 'the qualified compiler SDK inventory changed')
    tools = {str(Path(name).resolve()): sha(name) for name in (base.CXX, TASKSET, sys.executable)}
    host = base.host_inventory(environment)
    machine = base.machine()
    fixture = asset()
    ROOT.mkdir(mode=0o700)
    for name in ('tmp', 'cache'):
        (ROOT / name).mkdir(mode=0o700)
    save(dict(stage='prepared', complete=False, passed=False, ownership_closed=True, active=False,
              source_commit=revision, project_inputs=sources, environment=environment, host=host, tools=tools,
              sdk=dict(path=str(base.SDK), sha256=base.SDK_SHA), machine=machine, cpu=machine['affinity'][0],
              fixture=fixture, build=build_commands(), limits=LIMITS, plan=PLAN, processes=[]))


def dependencies(row):
    allowed = json.loads(base.SDK.read_text()) | row['host']['files'] | row['tools'] | row['project_inputs']
    actual = {}
    for index in range(2):
        line = (ROOT / f'unit{index}.d').read_text().replace('\\\n', ' ')
        name, sep, value = line.partition(':')
        need(sep and Path(name) == ROOT / f'unit{index}.o', 'bad compiler dependency file')
        for path in shlex.split(value):
            resolved = str((P / path).resolve())
            digest = sha(resolved)
            need(allowed.get(resolved) == digest, 'compiler input outside the pinned inventory: ' + resolved)
            actual[resolved] = digest
    return actual


def decision(processes):
    pairs = {case: [] for case in CASES}
    for first, second in zip(processes[::2], processes[1::2], strict=True):
        reference, candidate = (first, second) if first['arm'] == 0 else (second, first)
        for case in CASES:
            a = reference['cases'][str(case)]
            b = candidate['cases'][str(case)]
            need([s['checksum'] for s in a] == [s['checksum'] for s in b], 'timed output changed')
            pairs[case].append(statistics.median(s['ns_per_expert'] for s in b)
                               / statistics.median(s['ns_per_expert'] for s in a))
    return {str(case): dict(time_ratios=ratios, geometric_mean=statistics.geometric_mean(ratios),
                           advance=all(ratio < 1 for ratio in ratios)) for case, ratios in pairs.items()}


def execute(action):
    row = json.loads((ROOT / 'record.json').read_text())
    need(committed()[KEY] == compact(row) and not row['active'] and row['ownership_closed']
         and base.pins(P, row['source_commit'], SOURCES) == row['project_inputs']
         and base.machine() == row['machine'] and asset() == row['fixture']
         and row['build'] == build_commands() and row['limits'] == LIMITS and row['plan'] == PLAN
         and sha(base.SDK) == row['sdk']['sha256']
         and all(sha(path) == digest for path, digest in (row['tools'] | row['host']['files']).items()),
         'committed source, toolchain, environment or fixture changed')
    building = action == 'build'
    index = None if building else int(action)
    need((building and row['stage'] == 'prepared') or
         (not building and row['stage'] in ('built', 'running') and len(row['processes']) == index),
         'select the next committed stage')
    binary = ROOT / KEY
    owner = base.owned.Owner(ROOT / ('owned-' + action))
    def run(label, argv):
        entry, stdout, _ = owner.run(label, argv, row['environment'], P, **LIMITS)
        need(base.owned.closed(entry) and entry['exit_code'] == 0, 'failed owned CPU command: ' + label)
        return stdout

    try:
        if building:
            for i, command in enumerate(row['build']):
                stdout = run('build-' + str(i), command)
            known = json.loads(base.SDK.read_text()) | row['host']['files'] | row['tools']
            objects = {str(ROOT / f'unit{i}.o') for i in range(2)}
            link = [str(Path(line).resolve()) for line in stdout.read_text().splitlines() if line.startswith('/')]
            link_inputs = {path: sha(path) for path in link if path not in objects}
            need(set(link) >= objects and link_inputs and all(known.get(path) == value for path, value in link_inputs.items()),
                 'link inputs differ from the qualified toolchain inventory')
            row.update(stage='built', binary=dict(path=str(binary), sha256=sha(binary), bytes=binary.stat().st_size),
                       compiled=dependencies(row), link_inputs=link_inputs)
        else:
            need(sha(binary) == row['binary']['sha256'] and binary.stat().st_size == row['binary']['bytes']
                 and dependencies(row) == row['compiled']
                 and all(sha(path) == value for path, value in row['link_inputs'].items()), 'built inputs or executable changed')
            arm = ORDER[index]
            f = row['fixture']
            output = run('gate-up', [TASKSET, '-c', str(row['cpu']), str(binary), str(arm), f['identity']['path'],
                                     str(f['gate']), str(f['up'])]).read_text().splitlines()
            need(len(output) >= 2 and output[0] == '32 experts, four activation rows and the -128 fallback matched bitwise',
                 'exact arithmetic report missing')
            timer = re.fullmatch(r'timer_seconds=(\d+\.\d+)', output[1])
            need(timer is not None and 0 < 2 * float(timer[1]) < MIN_BATCH_SECONDS * PLAN['timing']['timer_fraction_limit'],
                 'batch timer overhead exceeds the committed limit')
            cases = {str(case): [] for case in CASES}
            for line in output[2:]:
                m = STATS.fullmatch(line)
                need(m is not None, 'bad CPU sample row')
                case, sample, seconds, ns, checksum = m.groups()
                need(case in cases and int(sample) == len(cases[case]) and float(seconds) >= MIN_BATCH_SECONDS
                     and float(ns) > 0 and math.isfinite(float(checksum)), 'ineligible CPU sample')
                cases[case].append(dict(seconds=float(seconds), ns_per_expert=float(ns), checksum=checksum))
            need(all(len(samples) == 5 for samples in cases.values()) and asset() == f and sha(binary) == row['binary']['sha256'],
                 'missing samples or changed expert fixture or executable')
            row['processes'].append(dict(index=index, arm=arm, timer_read_seconds=float(timer[1]),
                                         cases=cases, ownership_closed=True))
            last = index == len(ORDER) - 1
            row.update(stage='closed' if last else 'running', passed=last, complete=last)
            if last:
                row['decision'] = decision(row['processes'])
    except BaseException as exc:
        row.update(stage='failed', passed=False, complete=False, error=repr(exc), failed_action=action)
        raise
    finally:
        row['active'] = owner.active is not None
        row['ownership_closed'] = not row['active'] and all(base.owned.closed(entry) for entry in owner.commands)
        save(row)
    print(KEY, row['stage'], flush=True)


if __name__ == '__main__':
    action, = sys.argv[1:]
    need(action in ('prepare', 'build', *map(str, range(len(ORDER)))), 'select one biased-grid stage')
    with (base.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        base.guards.no_model_owners([])
        prepare() if action == 'prepare' else execute(action)
