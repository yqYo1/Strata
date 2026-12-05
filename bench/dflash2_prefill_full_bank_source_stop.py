"""Check real STOP during an ordinary immutable expert-bank upload."""

import fcntl
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import dflash2_prefill_full_bank_source_context as context
import dflash2_prefill_sweep_restore as restore
from native_request_protocol import RequestProtocol

bank, basis, require = context.bank, context.basis, context.require
validation, owned = basis.validation, context.capacity.owner_module
build = context.build
ROOT = bank.B / 'dflash2-prefill-full-bank-stop-v1'
BASE = build.ROOT / 'build'
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_full_bank_stop_v1'
RECEIPT = ROOT / 'record.json'
ORDER = ('slab', 'immutable', 'stop')
READ = 16385
PROBE = 'STRATA_DIAG_FULL_BANK_STOP'
WAITING = 'strata full-bank STOP: waiting after 32 accepted copies'
RETIRED = 'strata full-bank STOP: accepted=32 unpublished=1 owners_live=1 compute=0 copy=0'
LIBRARY = 'libstrata_prefill.a'
PREFILL = 'src/prefill/prefill.cpp'
LAYER = 'src/prefill/layer_major.inc'


def probe_source(text):
    def insert(before, addition):
        require(text.count(before) == 1, 'diagnostic source anchor changed')
        return text.replace(before, addition + before)

    text = insert('    cudaError_t compute_drain = cudaSuccess, copy_drain = cudaSuccess;\n', '''
    // Diagnostic link only. Pause once at the existing STOP checkpoint.
    static bool probe_available = [] {
        const char* value = std::getenv("STRATA_DIAG_FULL_BANK_STOP");
        return value && std::strcmp(value, "1") == 0;
    }();
    bool probe_cancelled = false;
''')
    text = insert('        return compute_drain == cudaSuccess && copy_drain == cudaSuccess;\n', '''
        if (probe_cancelled) {
            const bool unpublished = std::all_of(residency.begin(), residency.end(),
                [](int32_t slot) { return slot == -1; });
            const bool owners_live = m.src && !source_views.empty() &&
                m.src->resident_layer(0).data == source_views.front().data &&
                layer_cache.device_slot(0);
            std::fprintf(stderr, "strata full-bank STOP: accepted=32 unpublished=%d owners_live=%d compute=%d copy=%d\\n",
                int(unpublished), int(owners_live), int(compute_drain), int(copy_drain));
        }
''')
    return insert('            if (source_view_on && (e % 32) == 0 && should_stop && should_stop()) {\n', '''
            if (probe_available && full_bank_view && source_view_on && layer == 0 && e == 32) {
                probe_available = false;
                std::fprintf(stderr, "strata full-bank STOP: waiting after 32 accepted copies\\n");
                std::fflush(stderr);
                const auto deadline = Clock::now() + std::chrono::seconds(5);
                while (should_stop && !should_stop() && Clock::now() < deadline)
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                if (!should_stop || !should_stop()) {
                    err = "diagnostic full-bank STOP deadline";
                    return false;
                }
                probe_cancelled = true;
            }
''')


def identity(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=bank.sha(path))


def native_basis():
    native = bank.previous.read(build.ROOT / 'record.json')
    build.context().check(native)
    physical = validation.committed(bank.RESULT, (context.KEY,))
    require(physical['stage'] == 'closed' and physical['passed'] and physical['ownership_closed']
            and not physical['active'] and physical['plan']['native_build_sha256'] == bank.signature(bank.builder.compact(native))
            and tuple(physical['outcomes']) == ('slab', 'immutable')
            and all(v['final_slot_consumed'] and not v['fresh_faults'] for v in physical['outcomes'].values()),
            'require the exact closed full-context pair and its retained engine')
    return native


def commands(native):
    cc = bank.previous.read(BASE / 'compile_commands.json')
    command, = (c for c in cc if c['file'] == str(build.TREE / PREFILL))
    original = command['output']
    require(command['directory'] == str(BASE), 'unexpected compiler directory')
    tool = '/usr/bin/ninja'
    emitted = subprocess.check_output([tool, '-C', str(BASE), '-t', 'commands', 'strata'],
                                      text=True, timeout=30).splitlines()
    archive_rule, = (l for l in emitted if '/usr/bin/ar qc ' + LIBRARY + ' ' in l)
    members = shlex.split(archive_rule.split('/usr/bin/ar qc ', 1)[1].split(' && ', 1)[0])
    require(members[0] == LIBRARY and members[1:].count(original) == 1, 'unexpected prefill archive rule')
    suffix = emitted[-1]
    require(suffix.startswith(': && ') and suffix.endswith(' && :'), 'unexpected serving link rule')
    link = shlex.split(suffix[5:-5])
    require(link[link.index('-o') + 1] == 'strata' and link.count(LIBRARY) == 1, 'unexpected serving target')
    proof = native['actual_inputs']
    pins = {str(Path(path).resolve()): digest for group in bank.previous.ACTUAL for path, digest in proof[group].items()}
    operands = [p for p in link[1:] + members[1:] if p.endswith(('.o', '.a', '.so'))]
    for operand in operands:
        p = (BASE / operand).resolve()
        require(pins.get(str(p)) == bank.sha(p), 'unfrozen linker operand: ' + operand)

    deps = subprocess.check_output([tool, '-C', str(BASE), '-t', 'deps'], text=True, timeout=30)
    header = str(build.TREE / LAYER)
    # Ninja prints four spaces before each dependency.
    includes = [block for block in deps.split('\n\n') if header in [l.strip() for l in block.splitlines()[1:]]]
    require(len(includes) == 1 and includes[0].startswith(original + ':'), 'the changed body must belong to one TU')
    deps_paths = {str((BASE / l.strip()).resolve()) for l in includes[0].splitlines()[1:] if l.strip()}
    require(all(p in pins for p in deps_paths), 'missing original compiler input')
    compiler = shlex.split(command['command'])
    require(compiler[compiler.index('-o') + 1] == original and compiler[compiler.index('-c') + 1] == command['file'],
            'unexpected prefill compile inputs')
    obj = str(ROOT / 'prefill.cpp.o')
    arc = str(ROOT / LIBRARY)
    compiler[compiler.index('-o') + 1] = obj
    compiler[compiler.index('-c') + 1] = str(ROOT / 'prefill.cpp')
    compiler += ['-iquote', str((build.TREE / PREFILL).parent), '-MD', '-MF', str(ROOT / 'prefill.d')]
    original_link = link.copy()
    original_link[link.index('-o') + 1] = str(ROOT / 'baseline')
    link[link.index('-o') + 1] = str(ROOT / 'strata')
    link[link.index(LIBRARY)] = arc
    return dict(compile=compiler, archive=['/usr/bin/ar', 'qc', arc,
                    *(obj if p == original else p for p in members[1:])],
                index=['/usr/bin/ranlib', arc], baseline=original_link, candidate=link), deps_paths, pins


def compact(row):
    return {k: v for k, v in row.items() if k != 'dependency_paths'}


def save(row):
    bank.stage.write(RECEIPT, row)
    table = bank.previous.read(bank.RESULT)
    table[KEY] = compact(row)
    bank.stage.write(bank.RESULT, table)


def serve_basis(ctx):
    previous = bank.previous.read(ctx.ROOT / 'record.json')
    require(ctx.compact(previous) == validation.committed(bank.RESULT, (restore.KEY,))
            and previous['stage'] == 'closed' and previous['passed'] and previous['ownership_closed']
            and not previous['active'], 'require the closed primary serving reference')
    short, = (case for case in previous['plans'] if case['name'] == 'short-copy')
    manifest = previous['runtime_manifest']
    paths = bank.previous.read(Path(manifest['path']))
    require(bank.sha(manifest['path']) == manifest['sha256']
            and all(bank.sha(p) == digest for p, digest in paths.items())
            and all(bank.sha(p) == digest for p, digest in previous['drafter_assets'].items())
            and all(bank.sha(item['path']) == item['sha256'] for item in previous['native_validation_probe'].values())
            and previous['boot'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
            and previous['driver'] == bank.builder.guards.driver_guard(), 'serving inputs or platform changed')
    basis.comparison.shared.models.model_pins(previous['configuration'], previous['model_assets'], full=False)
    return previous, short


def setup(revision):
    native = native_basis()
    ctx = restore.experiment()
    previous, short = serve_basis(ctx)
    physical = bank.previous.read(context.physical.ROOT / 'record.json')
    require(all(previous[k] == physical[k] for k in ('boot', 'driver', 'model_assets', 'native_validation_probe',
                                                    'runtime_manifest', 'vocab_size')), 'serving and physical assets differ')
    env = ctx.environment(previous, short)
    require(bank.signature(env) == short['environment_sha256'], 'original serving environment changed')
    env.update(STRATA_SYCL_CACHE_SCRATCH_LEASE='0', STRATA_SYCL_PREFILL_MIXED_SCRATCH='0',
               STRATA_SYCL_PREFILL_MOE_SPLIT_ACCUMULATOR='0', STRATA_PREFILL_LAYER_MAJOR_R_GPU='8192')
    env[restore.sweep.AUDIT] = '0'
    args = short['command'].copy()
    args[0] = str(ROOT / 'strata')
    profile = 'data/expert-profile.bin'
    require(validation.git('show', native['native_base_commit'] + ':' + profile) == (bank.P / profile).read_bytes(),
            'primary expert ranking changed')
    args[args.index('--expert-profile') + 1] = str(bank.P / profile)
    for flag in ('--prompt-cache', '--conversation-cache-mib'):
        args[args.index(flag) + 1] = '0'
    require(args[1] == '--serve' and args[args.index('--prefill') + 1] == '8192', 'unexpected serving arguments')
    wire = restore.primary.restore.protocol.wire(tuple(i % 4096 for i in range(READ)), 1)
    cmds, deps, consumed = commands(native)
    names = (THIS, restore.THIS, restore.sweep.THIS, restore.primary.THIS, profile,
             'tools/sycl/native_request_protocol.py', 'AGENTS.md', 'docs/ARTIFACT_RETENTION.md')
    pins = context.pin_reader(context.physical.experiment().source_pins, names)(revision)
    before = (build.TREE / LAYER).read_text()
    after = probe_source(before)
    plan = dict(source_commit=revision, native_source_commit=native['native_source_commit'],
                source_pins=bank.signature(pins), native_build_sha256=bank.signature(bank.builder.compact(native)),
                base_binary=native['binaries']['strata'], commands=cmds, dependency_sha256=bank.signature(sorted(deps)),
                original_link_inputs_sha256=bank.signature(consumed),
                archive_tools={p:bank.sha(p) for p in ('/usr/bin/ar', '/usr/bin/ranlib')},
                serving_receipt_sha256=bank.signature(ctx.compact(previous)),
                body_overlay_sha256=hashlib.sha256(after.encode()).hexdigest(),
                wire_sha256=hashlib.sha256(wire).hexdigest(), serve_command=args, order=list(ORDER),
                build_env=dict(native['recipe']['environment'], TMPDIR=str(ROOT / 'tmp'), XDG_CACHE_HOME=str(ROOT / 'cache')),
                case_env_sha256={arm:bank.signature(case_env(arm, env, short['root'])) for arm in ORDER},
                scope='One function-body-only diagnostic object on the retained engine. Exact original relink first. '
                      'Cancel the ordinary 512-slot immutable path after 32 accepted transfers/by the normal STOP wire. '
                      'Check checked retirement, no publication and same-process fresh retry against two fresh controls.',
                retention='One diagnostic object/archive and executable for the pending STOP test. '
                          'Keep all original base outputs untouched; retire proof copies after closure.')
    return plan, deps, after, env, short['root'], wire, previous


def case_env(arm, env, old_root):
    new = str(ROOT / arm)
    result = {k: v.replace(old_root, new) for k, v in env.items()}
    result[context.SOURCE] = '1' if arm == 'slab' else 'full'
    if arm == 'stop':
        result[PROBE] = '1'
    return result


def check(row):
    require(validation.committed(bank.RESULT, (KEY,)) == compact(row) and not row['active']
            and row['ownership_closed'], 'commit the exact preceding diagnostic stage')
    setup_state = setup(row['plan']['source_commit'])
    plan, deps, text, _, _, wire, _ = setup_state
    require(plan == row['plan'] and sorted(deps) == row['dependency_paths']
            and (ROOT / 'layer_major.inc').read_text() == text
            and (ROOT / 'prefill.cpp').read_bytes() == (build.TREE / PREFILL).read_bytes()
            and (ROOT / 'request.bin').read_bytes() == wire, 'frozen STOP experiment changed')
    return setup_state


def prepare():
    require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'inspect any earlier STOP attempt')
    revision = validation.git('rev-parse', 'HEAD').decode().strip()
    plan, deps, text, _, _, wire, _ = setup(revision)
    ROOT.mkdir(mode=0o700)
    for d in (ROOT, *(ROOT / arm for arm in ORDER)):
        for part in ('tmp', 'cache'):
            (d / part).mkdir(mode=0o700, parents=True)
    (ROOT / 'layer_major.inc').write_text(text)
    (ROOT / 'prefill.cpp').write_bytes((build.TREE / PREFILL).read_bytes())
    (ROOT / 'request.bin').write_bytes(wire)
    save(dict(stage='prepared', plan=plan, dependency_paths=sorted(deps), outcomes={}, active=False,
              ownership_closed=True, complete=False, passed=False, speed_eligible=False))


def check_link_trace(log, candidate):
    native = bank.previous.read(build.ROOT / 'record.json')
    actual = native['actual_inputs']
    produced, external = actual['produced'] | actual['objects'], actual['links']
    seen = set()
    for value in log.read_text().splitlines():
        path = Path(value.strip())
        if not value.strip() or any(c.isspace() for c in value.strip()):
            continue
        if not path.is_absolute() and path.suffix not in ('.o', '.a') and '.so' not in path.name:
            continue
        path = (BASE / path).resolve()
        if path.is_relative_to(ROOT / 'tmp') and path.suffix == '.o' and not path.exists():
            continue
        if candidate and path == ROOT / LIBRARY:
            seen.add(str(path))
            continue
        key = str(path)
        require(path.is_file() and (produced.get(key) or external.get(key)) == bank.sha(path),
                'unfrozen actual linker input: ' + key)
        seen.add(key)
    expected = ROOT / LIBRARY if candidate else BASE / LIBRARY
    require(str(expected) in seen and len(seen & external.keys()) > 8
            and (not candidate or str(BASE / LIBRARY) not in seen), 'missing or duplicate prefill link input')
    return len(seen)


def compile_probe(row):
    plan, expected, *_ = check(row)
    require(row['stage'] == 'prepared', 'start from the committed build plan')
    owner = owned.Owner(ROOT / 'owned-build', lambda: bank.stage.write(ROOT / 'build-execution.json',
        dict(active=bool(owner.active), commands=owner.commands)))
    try:
        for name in ('baseline', 'compile', 'archive', 'index', 'candidate'):
            entry, out, err = owner.run(name, plan['commands'][name], plan['build_env'], BASE,
                wall=480, cpu=900, rss_cap=12 << 30, text_cap=16 << 20, file_cap=256 << 20, total_cap=1 << 30)
            require(owned.closed(entry) and entry['exit_code'] == 0, f'{name} failed: {err.read_text()[-1800:]}')
            if name == 'baseline':
                row['baseline_relink'] = identity(ROOT / 'baseline')
                require(all(row['baseline_relink'][f] == plan['base_binary'][f] for f in ('sha256', 'bytes')),
                        'original link did not reproduce the exact engine')
                row['baseline_link_files'] = check_link_trace(out, False)
            if name == 'compile':
                deps = shlex.split((ROOT / 'prefill.d').read_text().replace('\\\n', ' '))[1:]
                relocations = {ROOT / 'layer_major.inc': build.TREE / LAYER, ROOT / 'prefill.cpp': build.TREE / PREFILL}
                observed = {str(relocations.get((BASE / p).resolve(), (BASE / p).resolve())) for p in deps}
                require(observed == expected, 'diagnostic compiler dependency closure changed')
                row['replacement_object'] = identity(ROOT / 'prefill.cpp.o')
            if name == 'candidate':
                row['diagnostic_link_files'] = check_link_trace(out, True)
        row.update(stage='built', binary=identity(ROOT / 'strata'), archive=identity(ROOT / LIBRARY))
    except BaseException as error:
        row.update(stage='failed', error=repr(error))
        raise
    finally:
        row.update(active=bool(owner.active), ownership_closed=not owner.active and all(owned.closed(c) for c in owner.commands))
        save(row)


def complete(io, wire, vocab):
    io.send(wire)
    reply = RequestProtocol(READ, 1, vocab)
    while reply.done is None:
        reply.feed(io.line(240))
    return dict(token=reply.tokens[0], read=int(reply.done[14]), accepted=int(reply.done[6]),
                offered=int(reply.done[7]), reused=int(reply.done[8]))


def send_stop_at_checkpoint(io, log, start, wire):
    io.send(wire)
    require(io.line(30) == 'RESUME 0', 'cancelled request must start fresh')
    cutoff = time.monotonic() + 60
    with log.open('rb') as stream:
        stream.seek(start)
        prefix = b''
        while WAITING.encode() not in prefix:
            require(time.monotonic() < cutoff and not io.exit_watch.poll(0), 'no accepted-copy checkpoint')
            io.poll()
            prefix += stream.read()
            require(len(prefix) <= 2 << 20, 'checkpoint log budget')
            time.sleep(.001)
    io.send(b'STOP\n')
    require(io.line(20) == 'REUSED 0', 'cancelled bank produced progress')
    done = io.line(20).split()
    require(len(done) == 15 and done[:3] == ['DONE', '0', str(READ)]
            and done[5:9] == ['cancel', '0', '0', '0'] and done[14] == '0', 'unexpected STOP reply')


def run(row, arm):
    plan, _, _, template, old_root, wire, previous = check(row)
    require(row['stage'] == 'built' and tuple(row['outcomes']) == ORDER[:ORDER.index(arm)], 'run the next fresh case')
    require(all(identity(Path(row[key]['path'])) == row[key] for key in ('binary', 'archive', 'replacement_object')),
            'diagnostic executable or link inputs changed')
    env = case_env(arm, template, old_root)
    case = ROOT / arm
    outcome = dict(complete=False, host_probe_accepted=False)
    owner = owned.Owner(case / 'owned', lambda: bank.stage.write(case / 'execution.json',
        dict(active=bool(owner.active), commands=owner.commands, outcome=outcome)))
    log = case / 'owned' / (arm + '.stderr')
    journal = subprocess.check_output(['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'],
                                      text=True, timeout=15)
    cursor, = (line.removeprefix('-- cursor: ') for line in journal.splitlines() if line.startswith('-- cursor: '))

    def interact(io, _entry):
        while (line := io.line(300)).startswith('INFO '):
            pass
        require(line == 'READY 262144 stop', 'unexpected serving context or STOP capability')
        if arm == 'stop':
            send_stop_at_checkpoint(io, log, log.stat().st_size, wire)
        outcome['output'] = complete(io, wire, previous['vocab_size'])
        io.send(b'QUIT\n')
        io.exit(40)

    try:
        entry, _, stderr = owner.run(arm, plan['serve_command'], env, bank.P, interaction=interact,
            wall=900, cpu=1800, rss_cap=104 << 30, text_cap=16 << 20, file_cap=32 << 20, total_cap=256 << 20)
        outcome['native_exit_code'] = entry['exit_code']
        require(owned.closed(entry) and entry['exit_code'] == 0, 'native process did not close normally')
        text = stderr.read_text()
        outcome['provider'] = validation.preload_evidence(text, entry['pid'])
        require(outcome['provider']['loader'] == previous['native_validation_probe']['loader']['path']
                and not re.search(r'UR_RESULT_ERROR_|ZE_RESULT_ERROR_|teardown uncertain|cleanup failed', text),
                'runtime validation failed')
        arms = text.split('strata MoE expert bank: ')
        require(len(arms) == (3 if arm == 'stop' else 2), 'full-bank request count differs')
        for frame in arms[1:]:
            require('effective_slots=512 staged=0 ' in frame.splitlines()[0], 'ordinary full bank was not selected')
            context.require_source(frame, 'slab' if arm == 'slab' else 'immutable')
        require(text.count(WAITING) == text.count(RETIRED) == int(arm == 'stop'), 'missing or unexpected checked abort')
        outcome['state_hash'] = context.capacity.one(arms[-1], r'^strata serve: STATE_HASH (L=.*)$',
                                                     'successful request active state')
        tail, vram = context.capacity.one(arms[-1],
            r'^strata DFlash2: eager, prompt_tail_rows=(\d+) cold_prefix=0 vram_bytes=(\d+)$', 'DFlash2 handoff')
        require(int(tail) == 2046 and int(vram) > 0, 'unexpected DFlash2 handoff geometry')
        outcome['dflash2'] = dict(rows=int(tail), vram_bytes=int(vram))
        if arm != 'slab':
            require(all(outcome[k] == row['outcomes']['slab'][k] for k in ('output', 'state_hash', 'dflash2')),
                    'successful output, active state or decode handoff changed')
        if arm == 'stop':
            require(WAITING in arms[1] and RETIRED in arms[1] and 'strata prefill attention bank:' not in arms[1]
                    and 'strata DFlash2: eager,' not in arms[1], 'cancelled request published a partial prefill')
            basis.comparison.shared.models.model_pins(previous['configuration'], previous['model_assets'], full=True)
        outcome.update(complete=True, host_probe_accepted=True)
    except BaseException as error:
        outcome['error'] = repr(error)
    finally:
        validation.finish(outcome, owner, cursor, previous['boot'])
        outcome['passed'] = outcome['passed'] and outcome.get('driver_after') == previous['driver']
        row['outcomes'][arm] = outcome
        row.update(stage=('closed' if arm == 'stop' else 'built') if outcome['passed'] else 'failed',
                   active=bool(owner.active), ownership_closed=outcome['ownership_closed'],
                   complete=outcome['passed'] and arm == 'stop', passed=outcome['passed'] and arm == 'stop')
        save(row)
    require(outcome['passed'], outcome.get('error') or 'inspect STOP postconditions')


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', 'build', *ORDER),
            'use the pinned interpreter and a declared stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        if action == 'prepare':
            prepare()
        else:
            row = bank.previous.read(RECEIPT)
            compile_probe(row) if action == 'build' else run(row, action)
