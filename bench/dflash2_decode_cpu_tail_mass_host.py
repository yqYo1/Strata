"""Run the built weighted-tail fixture in a private output directory."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from dflash2_decode_cpu_tail_mass_build import MASS, bank, require
from dflash2_prefill_rank_build import builder, check, legacy, validation


THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
LIMITS = dict(wall=30, cpu=30, rss_cap=1 << 30, text_cap=256 << 10,
              file_cap=1 << 20, total_cap=2 << 20)


def main():
    require(sys.executable == bank.basis.reference.model.PYTHON and len(sys.argv) == 1,
            'select the pinned weighted-tail host fixture')
    root = MASS.root
    case = root / 'host'
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        row = bank.previous.read(root / 'record.json')
        require(legacy.retained.closed(row, 'built') and MASS.host_label not in row and not case.exists(),
                'require the closed build and a fresh weighted-tail host fixture')
        check(row, variant=MASS)
        revision = validation.git('rev-parse', 'HEAD').decode().strip()
        owner_path = Path(builder.ownership.__file__).resolve().relative_to(bank.P).as_posix()
        sources = {}
        for name in (THIS, owner_path):
            path = bank.P / name
            require(path.read_bytes() == validation.git('show', f'{revision}:{name}'),
                    'commit the host fixture launcher input: ' + name)
            sources[name] = bank.sha(path)

        binary = row['binaries'][MASS.host_target]
        for sub in ('tmp', 'cache'):
            (case / sub).mkdir(parents=True, mode=0o700)
        env = dict(row['recipe']['environment'], TMPDIR=str(case / 'tmp'), XDG_CACHE_HOME=str(case / 'cache'))
        owner = builder.ownership.Owner(case / 'owned',
            lambda: bank.stage.write(case / 'execution.json', owner.commands))
        result = dict(passed=False, binary=binary,
                      plan=dict(source_commit=revision, sources=sources, limits=LIMITS,
                                environment_sha256=bank.signature(env)))
        try:
            require(bank.sha(binary['path']) == binary['sha256'], 'weighted-tail fixture executable changed')
            entry, out, err = owner.run(MASS.host_label.replace('_', '-'), [binary['path']], env, case, **LIMITS)
            result.update(exit_code=entry['exit_code'], stdout_sha256=bank.sha(out))
            require(builder.ownership.closed(entry) and entry['exit_code'] == 0 and not err.read_bytes()
                    and out.read_text() == MASS.host_success and bank.sha(binary['path']) == binary['sha256'],
                    'weighted-tail dispatch bounds checks failed')
            result['passed'] = True
        except BaseException as error:
            result['error'] = repr(error)
            raise
        finally:
            row[MASS.host_label] = result
            row['commands'] += owner.commands
            row['active'] = owner.active is not None
            row['ownership_closed'] = not row['active'] and all(builder.ownership.closed(x) for x in row['commands'])
            legacy.KEY, legacy.ROOT = MASS.key, root
            builder.KEY, builder.ROOT = MASS.key, root
            legacy.save(row)
        print(MASS.host_success, end='', flush=True)


if __name__ == '__main__':
    main()
