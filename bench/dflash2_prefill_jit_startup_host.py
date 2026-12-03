"""Replay the exact built startup tests in an isolated fixture budget."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_jit_startup_build as build


bank, require = build.bank, build.require
KEY = 'dflash2_prefill_jit_startup_host_v2'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
BUILT = '299d6ad0cced0ce232b755c6332bae01590665b2'
STOPPED = '27aafb6125ce8f5a5a2f8321a105a20ea8d0873c'
TARGETS = ('expert_layout_test', 'file_expert_source_test')
LIMITS = dict(wall=60, cpu=60, rss_cap=1 << 30, text_cap=256 << 10,
              file_cap=16 << 20, total_cap=64 << 20)


def sealed_build():
    row = bank.previous.read(build.ROOT / 'record.json')
    built = bank.previous.historic(BUILT, build.KEY)
    stopped = bank.previous.historic(STOPPED, build.KEY)
    keys = set(built) - {'ownership_closed'}
    prior = bank.previous.read(build.ROOT / 'host_ownership.json')
    item, = prior
    require(build.retained.closed(built, 'built') and not stopped['active'] and not stopped['host']['passed']
            and build.builder.compact(row) == stopped and set(stopped) == set(built) | {'host'}
            and all(stopped[k] == built[k] for k in keys)
            and item['exit_code'] == -25 and item['error'] == "RuntimeError('artifact cap')"
            and item['direct_child_reaped'] and item['session_empty'] and not item['survivors'],
            'bind the original built image and the terminal, unsuccessful host proof')
    build.check(row)
    return row, bank.signature(built)


def plan(revision):
    native, identity = sealed_build()
    source = dict(bank.stage.source.blobs(bank.P, revision, (THIS, build.THIS)))
    require(all(raw == (bank.P / name).read_bytes() for name, raw in source.items()),
            'commit the exact isolated host controller before running')
    env = dict(native['recipe']['environment'], **native['host_plan']['env'])
    env.update(TMPDIR=str(ROOT / 'tmp'), XDG_CACHE_HOME=str(ROOT / 'cache'))
    binaries = {target: native['binaries'][target] for target in TARGETS}
    commands = {target: [binary['path']] for target, binary in binaries.items()}
    commands['expert_layout_test'].append(str(build.TREE / 'tests/data/native_experts'))
    return dict(source_commit=revision, controllers=bank.stage.hashed(source), build_sha256=identity,
                binaries=binaries, environment_sha256=bank.signature(env), commands=commands,
                budgets=LIMITS, stopped=STOPPED), env


def save(row):
    bank.stage.write(ROOT / 'record.json', row)
    current = bank.previous.read(bank.RESULT)
    current[KEY] = row
    bank.stage.write(bank.RESULT, current)


def prepare():
    require(not ROOT.exists() and KEY not in build.validation.committed(bank.RESULT), 'fresh isolated host plan only')
    revision = build.validation.git('rev-parse', 'HEAD').decode().strip()
    fields, _ = plan(revision)
    ROOT.mkdir(mode=0o700)
    for name in ('tmp', 'cache', 'owned'):
        (ROOT / name).mkdir(mode=0o700)
    save(dict(fields, stage='prepared', active=False, complete=False, passed=False, ownership_closed=True,
              outcomes={}))


def execute():
    row = bank.previous.read(ROOT / 'record.json')
    expected, env = plan(row['source_commit'])
    require(row == build.validation.committed(bank.RESULT, (KEY,)) and row['stage'] == 'prepared'
            and all(row[key] == value for key, value in expected.items()) and not (ROOT / 'ownership.json').exists(),
            'commit the prepared isolated host recipe')
    owner = build.builder.ownership.Owner(ROOT / 'owned', lambda: bank.stage.write(ROOT / 'ownership.json', owner.commands))
    try:
        for target, argv in row['commands'].items():
            item, out, err = owner.run(target, argv, env, build.TREE, **row['budgets'])
            require(build.builder.ownership.closed(item) and item['exit_code'] == 0
                    and bank.sha(argv[0]) == row['binaries'][target]['sha256'], 'isolated host fixture failed: ' + target)
            if target == 'expert_layout_test':
                lines = out.read_text().splitlines()
                require(all(any(line.strip().startswith(marker) and line.endswith(' ok') for line in lines)
                            for marker in build.HOST_MARKERS), 'host startup cases missing')
            row['outcomes'][target] = dict(exit_code=0, stdout_sha256=bank.sha(out), stderr_sha256=bank.sha(err))
        row.update(stage='closed', passed=True, complete=True)
    except Exception as error:
        row.update(stage='failed', error=repr(error))
        raise
    finally:
        row['active'] = owner.active is not None
        row['ownership_closed'] = not row['active'] and all(build.builder.ownership.closed(item) for item in owner.commands)
        save(row)


def validated():
    row, identity = sealed_build()
    proof = build.validation.committed(bank.RESULT, (KEY,))
    require(build.retained.closed(proof, 'closed') and proof['build_sha256'] == identity
            and proof == bank.previous.read(ROOT / 'record.json') and set(proof['outcomes']) == set(TARGETS),
            'complete the isolated same-build startup checks')
    return row, identity, proof


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('prepare', 'run'),
            'select the pinned isolated fixture stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build.builder.guards.no_model_owners([])
        (prepare if action == 'prepare' else execute)()
