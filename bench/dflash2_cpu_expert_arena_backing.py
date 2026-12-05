"""Admit Linux THP for the real CPU expert arena using the retained width-four link."""

import fcntl
import math
from pathlib import Path
import re
import resource
import shlex
import subprocess
import sys

sys.dont_write_bytecode = True
import dflash2_decode_kv_compact_long_build as width_four
import dflash2_prefill_full_bank_source_stop as serving

bank, basis, require = serving.bank, serving.basis, serving.require
validation, owner = serving.validation, serving.owned
KEY = 'dflash2_cpu_expert_arena_backing_v1'
ROOT = bank.B / KEY.replace('_', '-')
BUILD = width_four.ROOT / 'build'
TREE = width_four.ROOT / 'source'
SOURCE = ROOT / 'source'
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
TARGET = 'sycl_fullfit_arena_source_bench'
ELF = ROOT / TARGET
ARCHIVE = 'libstrata_core.a'
ALLOCATOR = 'src/core/pinned.cu'
FIXTURE = 'tests/sycl/qsa_bf16_prefix_layout_bench.cpp'
READER = 'bench/sycl/fullfit_attention_overlap.hpp'
FILES = (ALLOCATOR, FIXTURE, READER)
ORIGINAL = '4270a3daf^'
ORDER = ('stock', 'advised')
ADVICE = 'STRATA_SYCL_EXPERT_ARENA_THP'
PAYLOAD = 50_292_326_400
PMD = 2 << 20
MIN_AVAILABLE_BYTES = 64 << 30
BOOT = Path('/proc/sys/kernel/random/boot_id')
THP = Path('/sys/kernel/mm/transparent_hugepage')
POLICY = (THP / 'enabled', THP / 'defrag', THP / 'hugepages-2048kB/enabled', THP / 'hpage_pmd_size')
BACKING = re.compile(r'^arena_backing phase=(loaded|fingerprinted) payload_bytes=(\d+) '
                     r'resident_bytes_lower=(\d+) pmd_bytes_lower=(\d+) pmd_bytes_upper=(\d+) '
                     r'swap_bytes_upper=(\d+)$', re.M)
COMPILE_BUDGET = dict(wall=480, cpu=900, rss_cap=12 << 30, text_cap=8 << 20,
                      file_cap=128 << 20, total_cap=1 << 30)
HOST_BUDGET = dict(wall=420, cpu=900, rss_cap=56 << 30, text_cap=512 << 10,
                   file_cap=2 << 20, total_cap=8 << 20)


def build_reference():
    native = bank.previous.read(width_four.ROOT / 'record.json')
    compact = bank.builder.compact(native)
    require(compact == validation.committed(bank.RESULT, (width_four.KEY,))
            and native['stage'] == 'built' and native['passed'] and native['complete']
            and native['ownership_closed'] and not native['active']
            and not native['actual_inputs']['partial_archive_reuse'] and not native['actual_inputs']['uncovered'],
            'retain the verified width-four build')
    foundation = bank.builder.original.ROOT / 'record.json'
    require(bank.sha(foundation) == native['foundation']['original_record_sha256'],
            'retained compiler foundation changed')
    tools = bank.previous.read(foundation)['toolchain'] | native['build_tools']
    for path in ('/usr/bin/ar', '/usr/bin/ranlib'):
        if path not in tools:
            tools[path] = bank.sha(path)
    require(all(bank.sha(path) == h for path, h in (tools | native['configured_files']).items()),
            'retained compiler or Ninja inputs changed')
    paths = {str(Path(p).resolve()): h
             for group in bank.previous.ACTUAL for p, h in native['actual_inputs'][group].items()}
    return native, bank.signature(compact), tools, paths


def sources(native, revision):
    result = {}
    for name in (*FILES, THIS):
        raw = validation.git('show', revision + ':' + name)
        require((bank.P / name).read_bytes() == raw, 'commit the exact admission input: ' + name)
        if name != THIS:
            old = validation.git('show', ORIGINAL + ':' + name)
            require(native['source_files'][name] == bank.sha(TREE / name) == bank.stage.hashed({name: old})[name],
                    'a retained translation unit changed before the THP experiment: ' + name)
        result[name] = raw
    return result


def recipe():
    # Read Ninja's generated recipe without changing the retained build tree.
    commands = subprocess.check_output(['/usr/bin/ninja', '-C', str(BUILD), '-t', 'commands', TARGET],
                                       text=True, timeout=30).splitlines()
    cs = bank.previous.read(BUILD / 'compile_commands.json')
    rebuilt, compiled, scans, archive_members = {}, {}, {}, []
    for label, name in (('allocator', ALLOCATOR), ('fixture', FIXTURE)):
        cmd, = (x for x in cs if x['file'] == str(TREE / name)
                and (label == 'allocator' or TARGET + '.dir/' in x['output']))
        argv = shlex.split(cmd['command'])
        require(cmd['directory'] == str(BUILD) and argv[argv.index('-c') + 1] == cmd['file']
                and argv[argv.index('-o') + 1] == cmd['output']
                and not {'-MD', '-MMD', '-MF', '-MT'} & set(argv), 'unexpected compiler recipe')
        obj = str(ROOT / (label + '.o'))
        argv[argv.index('-o') + 1] = obj
        argv[argv.index('-c') + 1] = str(SOURCE / name)
        if label == 'fixture':
            argv[1:1] = ['-I', str(SOURCE / READER.rsplit('/', 1)[0])]
        rebuilt[cmd['output']] = obj
        compiled[label] = [*argv, '-MD', '-MF', str(ROOT / (label + '.d'))]
        scan = argv.copy()
        del scan[scan.index('-o'):scan.index('-o') + 2]
        scan.remove('-c')
        scans[label] = [*scan, '-M', '-MT', obj, '-MF', str(ROOT / (label + '.scan'))]
        archive_members.append(cmd['output'])
    archive_line, = (line for line in commands if '/usr/bin/ar qc ' + ARCHIVE + ' ' in line)
    members = shlex.split(archive_line.split('/usr/bin/ar qc ', 1)[1].split(' && ', 1)[0])
    require(members[0] == ARCHIVE and members.count(archive_members[0]) == 1
            and archive_members[1] not in members, 'unexpected strata_core archive membership')
    sentinel, body, end = commands[-1].split(' && ')
    link = shlex.split(body)
    require(sentinel == end == ':' and '-Wl,-t' in link and link.count(ARCHIVE) == 1
            and link.count(archive_members[1]) == 1 and link[link.index('-o') + 1] == TARGET,
            'unexpected full-fit fixture linker rule')
    link[link.index('-o') + 1] = str(ELF)
    operands = [x for x in [*members[1:], *link] if x.endswith(('.a', '.o')) and x not in rebuilt and x != ARCHIVE]
    link = [str(ROOT / ARCHIVE) if x == ARCHIVE else rebuilt.get(x, x) for x in link]
    archive = ['/usr/bin/ar', 'qc', str(ROOT / ARCHIVE), *(rebuilt.get(x, x) for x in members[1:])]
    return dict(scan=scans, compile=compiled, archive=archive, index=['/usr/bin/ranlib', str(ROOT / ARCHIVE)],
                link=link), sorted({str((BUILD / p).resolve()) for p in operands})


def case_environment(native, pack, shard, arm):
    return dict(native['recipe']['environment'], TMPDIR=str(ROOT / 'tmp'), XDG_CACHE_HOME=str(ROOT / 'cache'),
                STRATA_UNBUFFERED_LOAD='0', STRATA_FULLFIT_WEIGHT_PACK=pack, STRATA_FULLFIT_WEIGHT_SHARD=shard,
                **{ADVICE: str(int(arm == 'advised'))})


def page_policy():
    return {str(p): p.read_text().strip() for p in POLICY}


def plan(revision):
    native, build_hash, tools, actual = build_reference()
    overlay = sources(native, revision)
    commands, operands = recipe()
    executables = {argv[0] for argv in (*commands['scan'].values(), *commands['compile'].values(),
                                       commands['archive'], commands['index'], commands['link'])}
    require(executables <= tools.keys(), 'native build tool missing from the pinned recipe')
    for path in operands:
        require(path in actual and bank.sha(path) == actual[path], 'unfrozen link operand: ' + path)
    platform = page_policy()
    require(platform[str(THP / 'hpage_pmd_size')] == str(PMD), '2 MiB PMD page size changed')
    prior, _ = serving.serve_basis(serving.restore.experiment())
    require(prior['driver'] == native['driver'], 'serving model reference differs')
    args = prior['draft_arguments']
    pack, shard = (args[args.index(flag) + 1] for flag in ('--pack', '--native'))
    env = dict(native['recipe']['environment'], TMPDIR=str(ROOT / 'tmp'), XDG_CACHE_HOME=str(ROOT / 'cache'))
    row = dict(source_commit=revision, sources=bank.stage.hashed(overlay), base_build_sha256=build_hash,
               pinned_link_operands={p: actual[p] for p in operands}, tools=tools, commands=commands, build_env=env,
               boot=BOOT.read_text().strip(), driver=native['driver'], page_policy=platform,
               memlock_limit=list(resource.getrlimit(resource.RLIMIT_MEMLOCK)),
               minimum_available_bytes=MIN_AVAILABLE_BYTES,
               pack=pack, shard=shard, model_assets_sha256=bank.signature(prior['model_assets']),
               cases={arm: dict(command=[str(ELF), '--arena-backing'],
                                environment_sha256=bank.signature(case_environment(native, pack, shard, arm)))
                      for arm in ORDER},
               scope='Load and fingerprint the actual private 48-layer arena before constructing a SYCL queue.',
               gate='Preserve data and normal closure. Report mapped PMD bounds, residency, swap and startup clocks. '
                    'Stock zero PMD and advised at least 90 percent at both observations qualify backing only.',
               retention='One diagnostic link using the retained width-four archive inputs. Keep the compact outcome '
                         'and retire this build and its captures after admission.')
    return row, overlay, native, actual


def compact(row):
    out = {k: v for k, v in row.items() if k != 'dependencies'}
    if 'dependencies' in row:
        out['dependency_sha256'] = bank.signature(row['dependencies'])
    return out


def save(row):
    bank.stage.write(ROOT / 'record.json', row)
    table = bank.previous.read(bank.RESULT)
    table[KEY] = compact(row)
    bank.stage.write(bank.RESULT, table)


def prepare():
    require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'inspect the original attempt')
    revision = validation.git('rev-parse', 'HEAD').decode().strip()
    proof, overlay, _, _ = plan(revision)
    ROOT.mkdir(mode=0o700)
    for name in ('tmp', 'cache'):
        (ROOT / name).mkdir(mode=0o700)
    for name in FILES:
        path = SOURCE / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(overlay[name])
    save(dict(plan=proof, stage='prepared', active=False, ownership_closed=True,
              complete=False, passed=False, outcomes={}))


def source_check():
    revision = validation.git('rev-parse', 'HEAD').decode().strip()
    proof, _, native, _ = plan(revision)
    print(f'Checked {len(proof["sources"])} committed inputs and {len(proof["pinned_link_operands"])} retained link '
          f'operands against {native["native_source_commit"]}. Plan SHA-256 {bank.signature(proof)}.')


def dependencies(suffix, proof, native, actual):
    result = {}
    for label in ('allocator', 'fixture'):
        raw = (ROOT / (label + suffix)).read_text().replace('\\\n', ' ')
        target, *paths = shlex.split(raw)
        require(target == str(ROOT / (label + '.o')) + ':' and paths, 'invalid compiler dependency set')
        files = {}
        for path in {str((BUILD / p).resolve()) for p in paths}:
            p = Path(path)
            digest = bank.sha(p)
            if p.is_relative_to(SOURCE):
                expected = proof['sources'].get(p.relative_to(SOURCE).as_posix())
            elif p.is_relative_to(TREE):
                expected = native['source_files'].get(p.relative_to(TREE).as_posix())
            elif path in actual:
                expected = actual[path]
            else:
                require(any(p.is_relative_to(prefix) for prefix in
                            ('/usr/include', '/usr/lib/gcc', '/opt/intel/oneapi/compiler')),
                        'unplanned new compiler input: ' + path)
                expected = digest
            require(digest == expected, 'compiler input changed: ' + path)
            files[path] = digest
        result[label] = dict(sorted(files.items()))
    observed = {path for dep in result.values() for path in dep}
    require({str(SOURCE / f) for f in FILES} <= observed and str(TREE / READER) not in observed,
            'full-fit reader must use only the projected arena changes')
    return result


def inspect_case(text, arm):
    extent = []
    for phase, payload, rss, low, high, swap in BACKING.findall(text):
        payload, rss, low, high, swap = map(int, (payload, rss, low, high, swap))
        require(payload == PAYLOAD and PAYLOAD * .99 <= rss <= PAYLOAD and 0 <= low <= high <= PAYLOAD and swap == 0,
                'weight arena residency or mapping coverage differs')
        extent.append(dict(phase=phase, payload_bytes=payload, resident_bytes_lower=rss,
                           pmd_bytes_lower=low, pmd_bytes_upper=high, swap_bytes_upper=swap))
    require([x['phase'] for x in extent] == ['loaded', 'fingerprinted'], 'expected two backing observations')
    millis = float(serving.context.capacity.one(text,
        r'^fullfit_attention_overlap arena=production layers=48 bytes=50292326400 load_ms=(\S+) layout=PASS$',
        'production arena load'))
    require(math.isfinite(millis) and millis > 0 and 'device=' not in text, 'invalid host-only admission')
    note = serving.context.capacity.one(text, r'^arena_backing allocator=(.+)$', 'actual allocator')
    require('using anonymous mmap' in note and ('MADV_HUGEPAGE accepted' in note) == (arm == 'advised'),
            'private anonymous arena or actual advice differs')
    fnv = serving.context.capacity.one(text, r'^arena_backing payload_fnv1a64=(\d+)$', 'full arena fingerprint')
    return dict(backing=extent, load_ms=millis, payload_fnv1a64=int(fnv), allocator=note)


def execute(action):
    row = bank.previous.read(ROOT / 'record.json')
    require(compact(row) == validation.committed(bank.RESULT, (KEY,))
            and not row['active'] and row['ownership_closed'], 'commit the preceding exact probe stage')
    proof, overlay, native, actual = plan(row['plan']['source_commit'])
    require(proof == row['plan'] and all((SOURCE / f).read_bytes() == overlay[f] for f in FILES),
            'frozen arena probe inputs changed')
    expected = {'scan': 'prepared', 'build': 'scanned', 'stock': 'built', 'advised': 'stock-passed'}
    require(row['stage'] == expected[action], 'run only the next declared stage')
    if action != 'scan':
        require(dependencies('.scan', proof, native, actual) == row['dependencies'],
                'frozen compiler dependency closure changed')
    (ROOT / action).mkdir(mode=0o700)
    task = owner.Owner(ROOT / action / 'owned', lambda: bank.stage.write(ROOT / action / 'execution.json',
                       dict(active=bool(task.active), commands=task.commands)))

    def command(name, argv, env=proof['build_env'], budget=COMPILE_BUDGET):
        entry, out, err = task.run(name, argv, env, BUILD, **budget)
        require(owner.closed(entry) and entry['exit_code'] == 0, f'{name} failed: {err.read_text()[-2000:]}')
        return out

    try:
        if action == 'scan':
            for name, argv in proof['commands']['scan'].items():
                command(name, argv)
            row.update(stage='scanned', dependencies=dependencies('.scan', proof, native, actual))
        elif action == 'build':
            for name, argv in proof['commands']['compile'].items():
                command(name, argv)
            require(dependencies('.d', proof, native, actual) == row['dependencies'],
                    'actual compiler inputs differ from the committed scan')
            for name in ('archive', 'index'):
                command(name, proof['commands'][name])
            trace = command('link', proof['commands']['link'])
            retained, new = verify_link(trace, proof, actual)
            row.update(stage='built', binary=serving.identity(ELF), link_inputs=retained, new_products=new)
        else:
            run_case(row, action, task, command, proof, native)
    except BaseException as e:
        row.update(stage='failed', error=repr(e))
        raise
    finally:
        row.update(active=bool(task.active), ownership_closed=not task.active and all(owner.closed(e) for e in task.commands))
        save(row)


def verify_link(trace, proof, actual):
    new = {str(p): bank.sha(p) for p in (ROOT / 'allocator.o', ROOT / 'fixture.o', ROOT / ARCHIVE)}
    retained = {}
    seen = set()
    for line in trace.read_text().splitlines():
        value = line.strip()
        if not value or any(c.isspace() for c in value):
            continue
        path = (BUILD / value).resolve()
        if path.suffix not in ('.o', '.a') and '.so' not in path.name:
            continue
        if path.is_relative_to(ROOT / 'tmp') and path.suffix == '.o' and not path.exists():
            continue
        key = str(path)
        if key in new:
            seen.add(key)
        else:
            require(key in actual and actual[key] == bank.sha(path), 'unfrozen actual linker input: ' + key)
            retained[key] = actual[key]
    require({str(ROOT / ARCHIVE), str(ROOT / 'fixture.o')} <= seen
            and str(BUILD / ARCHIVE) not in retained and len(retained) > 8,
            'the actual link must use the replacement archive and fixture')
    direct = {str((BUILD / p).resolve()) for p in proof['commands']['link'] if p.endswith(('.o', '.a'))}
    require(direct <= seen | retained.keys(), 'missing a direct linker input')
    return dict(sorted(retained.items())), new


def run_case(row, arm, task, command, proof, native):
    require(serving.identity(ELF) == row['binary']
            and all(bank.sha(p) == h for p, h in (row['link_inputs'] | row['new_products']).items()),
            'linked arena probe or actual link inputs changed')
    line, = (line for line in Path('/proc/meminfo').read_text().splitlines()
             if line.startswith('MemAvailable:'))
    _, available_kib, unit = line.split()
    require(unit == 'kB', 'unexpected MemAvailable units')
    available_bytes = int(available_kib) * 1024
    require(available_bytes >= proof['minimum_available_bytes'],
            'full-arena admission requires at least 64 GiB available before launch')
    env = case_environment(native, proof['pack'], proof['shard'], arm)
    require(bank.signature(env) == proof['cases'][arm]['environment_sha256'], 'arena launch environment changed')
    journal = subprocess.check_output(['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'],
                                      text=True, timeout=15)
    cursor, = (line.removeprefix('-- cursor: ') for line in journal.splitlines() if line.startswith('-- cursor: '))
    result = dict(available_before_bytes=available_bytes, host_probe_accepted=False)
    row['outcomes'][arm] = result
    try:
        out = command(arm, proof['cases'][arm]['command'], env, HOST_BUDGET)
        result.update(inspect_case(out.read_text(), arm), native_exit_code=0, host_probe_accepted=True)
    finally:
        validation.finish(result, task, cursor, proof['boot'])
    result['passed'] = (result['passed'] and result['driver_after'] == proof['driver']
                        and page_policy() == proof['page_policy'])
    require(result['passed'],
            'host admission ended with changed platform or failed ownership')
    if arm == 'stock':
        row['stage'] = 'stock-passed'
        return
    stock = row['outcomes']['stock']
    row['payload_matches'] = result['payload_fnv1a64'] == stock['payload_fnv1a64']
    require(row['payload_matches'], 'resident weight content differs')
    separated = all(s['pmd_bytes_upper'] == 0 and a['pmd_bytes_lower'] >= .9 * PAYLOAD
                    for s, a in zip(stock['backing'], result['backing'], strict=True))
    row.update(stage='closed', complete=True, passed=True, eligible_for_model_probe=separated)


def main(action):
    require(sys.executable == basis.reference.model.PYTHON
            and action in ('source-check', 'prepare', 'scan', 'build', *ORDER),
            'use the pinned interpreter and a declared stage')
    if action == 'source-check':
        source_check()
        return
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        if action == 'prepare':
            prepare()
        else:
            execute(action)


if __name__ == '__main__':
    main(*sys.argv[1:])
