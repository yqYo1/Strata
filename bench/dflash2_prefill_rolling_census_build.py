"""Project the rolling-upload observer onto the repaired two-pass engine."""

import fcntl
from pathlib import Path
import shlex
import subprocess
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_owned_kv_stage_warmup as repaired
import dflash2_prefill_two_pass_aot_speed as timing

bank, basis, require = repaired.bank, repaired.basis, repaired.require
parent = repaired.build
KEY = 'dflash2_prefill_rolling_census_native_v2'
ROOT = bank.B / KEY.replace('_', '-')
TREE = ROOT / 'source'
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
PATCH = '376aa54f4a0384bca8ce66ad3beebc279498ecfc'
UNIT = 'src/prefill/prefill.cpp'
WINDOW = 'src/prefill/moe_window.inc'
HEADER = 'include/strata/prefill/moe_upload_census.hpp'
HOST_SOURCE = 'tests/sycl/moe_upload_census_host.cpp'
ENABLE = b'#define STRATA_SYCL_PREFILL_ROLLING_CENSUS 1\n'
HOST_CXX = '/usr/bin/g++'
HOST_ROOT = ROOT / 'host'
HOST_BINARY = HOST_ROOT / 'rolling-census-host'
HOST_DEPFILE = HOST_ROOT / 'rolling-census-host.d'
HOST_ARGS = ['-std=c++20', '-O2', '-I', str(TREE / 'include'), str(TREE / HOST_SOURCE)]
HOST_COMMAND = [HOST_CXX, *HOST_ARGS, '-MD', '-MF', str(HOST_DEPFILE), '-o', str(HOST_BINARY)]
HOST_LIMITS = dict(wall=30, cpu=45, rss_cap=1 << 30, text_cap=256 << 10,
                   file_cap=2 << 20, total_cap=4 << 20)


def inputs(revision):
    measured = bank.previous.read(parent.ROOT / 'record.json')
    compact = bank.builder.compact(measured)
    require(timing.build.legacy.retained.closed(measured, 'built')
            and compact == basis.validation.committed(bank.RESULT, (parent.KEY,)),
            'require the exact repaired JIT build')
    fields, payload, original, base = parent.inputs(measured['source_commit'])
    require(fields['source_files'] == measured['source_files'] == bank.stage.hashed(payload)
            and fields['recipe'] == measured['recipe'], 'cannot reproduce the measured parent')

    changed = (WINDOW, HEADER, HOST_SOURCE)
    before = dict(bank.stage.source.blobs(bank.P, PATCH + '^', changed))
    after = dict(bank.stage.source.blobs(bank.P, PATCH, changed))
    require(all(payload[p] == before[p] and after[p] != before[p] for p in changed)
            and ENABLE not in payload[UNIT], 'the observer changes must have the exact measured preimages')
    after[UNIT] = ENABLE + payload[UNIT]
    payload.update(after)
    hashes = bank.stage.hashed(after)
    require(bank.stage.hashed(payload) == measured['source_files'] | hashes, 'another native input changed')

    source_names = (THIS, timing.THIS, parent.THIS, *changed)
    controls = dict(bank.stage.source.blobs(bank.P, revision, source_names))
    require(all((bank.P / p).read_bytes() == raw for p, raw in controls.items())
            and all(controls[p] == after[p] for p in changed), 'commit and preserve the observer inputs')
    speed = basis.validation.committed(bank.RESULT, (timing.KEY,))
    require(timing.build.legacy.retained.closed(speed, 'closed') and speed['decision']['candidate_eligible']
            and speed['arms']['control']['native_build_sha256'] == bank.signature(compact)
            and speed['arms']['control']['binary'] == measured['binaries']['strata']
            and all(bank.sha(arm['binary']['path']) == arm['binary']['sha256'] for arm in speed['arms'].values()),
            'both measured JIT and AOT serving images must stay available')

    prior, current = str(parent.ROOT), str(ROOT)
    recipe = measured['recipe']
    configure = [arg.replace(prior, current) for arg in recipe['configure']]
    require(configure[2:5] == [str(TREE), '-B', str(ROOT / 'build')], 'unexpected build recipe relocation')
    fields.update(source_commit=revision, native_source_commit=PATCH, overlay_commit=PATCH,
                  native_deltas=[*measured['native_deltas'], PATCH],
                  source_files=measured['source_files'] | hashes, overlays=fields['overlays'] | hashes,
                  controller_sources=fields['controller_sources'] | bank.stage.hashed(controls),
                  observer_parent_build_sha256=bank.signature(compact), speed_evidence_sha256=bank.signature(speed),
                  preserved_images=speed['arms'],
                  recipe=dict(configure=configure, targets=recipe['targets'],
                              environment={k: v.replace(prior, current) for k, v in recipe['environment'].items()}),
                  host_compiler_sha256=bank.sha(HOST_CXX), host_command=HOST_COMMAND, host_limits=HOST_LIMITS)
    return fields, payload, original, base


def host_paths(raw):
    _, dependencies = raw.replace('\\\n', ' ').split(':', 1)
    return {str(Path(name).resolve()): bank.sha(name) for name in shlex.split(dependencies)}


def expected_host_inputs(environment):
    return host_paths(subprocess.check_output(
        [HOST_CXX, *HOST_ARGS, '-M'], env=environment, text=True, timeout=20))


def host_environment(row):
    return dict(row['recipe']['environment'], TMPDIR=str(HOST_ROOT / 'tmp'),
                XDG_CACHE_HOME=str(HOST_ROOT / 'cache'))


def context():
    ctx = parent.context()
    ctx.KEY, ctx.ROOT, ctx.TREE, ctx.inputs = KEY, ROOT, TREE, inputs
    ctx.OVERLAYS = tuple(dict.fromkeys((*ctx.OVERLAYS, WINDOW, HEADER)))

    def prepare():
        require(not ROOT.exists() and KEY not in basis.validation.committed(bank.RESULT),
                'fresh rolling census build only')
        revision = basis.validation.git('rev-parse', 'HEAD').decode().strip()
        row, payload, _, _ = inputs(revision)
        ROOT.mkdir(mode=0o700)
        for name in ('owned', 'tmp', 'cache'):
            (ROOT / name).mkdir(mode=0o700)
        for name in ('tmp', 'cache'):
            (HOST_ROOT / name).mkdir(mode=0o700, parents=True)
        for name, raw in payload.items():
            path = TREE / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        dependencies = expected_host_inputs(host_environment(row))
        row.update(stage='prepared', commands=[], active=False, passed=False, complete=False,
                   ownership_closed=True, host_inputs_sha256=bank.signature(dependencies),
                   scope='One measured near-capacity observer, with no new GPU work or change to inference order.',
                   retention='Keep both measured serving arms for the imminent sustained comparison. '
                             'Retire this temporary third build when the rolling-census observation closes.')
        ctx.check(row, committed=False)
        ctx.save(row)

    ctx.prepare = prepare
    return ctx


def host(ctx):
    row = bank.previous.read(ROOT / 'record.json')
    ctx.check(row)
    environment = host_environment(row)
    require(row['stage'] == 'prepared' and row['ownership_closed'] and 'host_result' not in row
            and not HOST_BINARY.exists()
            and bank.signature(expected_host_inputs(environment)) == row['host_inputs_sha256'],
            'run the checked host case once before configuration')
    owner = bank.builder.ownership.Owner(HOST_ROOT / 'owned',
        lambda: bank.stage.write(HOST_ROOT / 'ownership.json', owner.commands))
    result = dict(passed=False)
    try:
        compiled, _, _ = owner.run('compile', HOST_COMMAND, environment, TREE, **HOST_LIMITS)
        require(bank.builder.ownership.closed(compiled) and compiled['exit_code'] == 0,
                'rolling census host compile failed')
        actual = host_paths(HOST_DEPFILE.read_text())
        require(bank.signature(actual) == row['host_inputs_sha256'], 'host compile closure changed')
        binary = bank.sha(HOST_BINARY)
        ran, stdout, stderr = owner.run('run', [str(HOST_BINARY)], environment, TREE, **HOST_LIMITS)
        require(bank.builder.ownership.closed(ran) and ran['exit_code'] == 0 and not stderr.read_bytes()
                and stdout.read_text().startswith('MoE census host controls passed:')
                and bank.sha(HOST_BINARY) == binary, 'rolling census host controls failed')
        result.update(passed=True, binary_sha256=binary, compiled_inputs=len(actual))
    except Exception as error:
        result['error'] = str(error)
        raise
    finally:
        row['host_result'] = result
        row['ownership_closed'] = owner.active is None and all(bank.builder.ownership.closed(e) for e in owner.commands)
        if not result['passed']:
            row['stage'] = 'failed'
        ctx.builder.ROOT, ctx.builder.KEY = ROOT, KEY
        ctx.save(row)
    print('Rolling census CPU controls passed.', flush=True)


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and
            action in ('prepare', 'host', 'configure', 'compile'), 'choose a pinned rolling-census build stage')
    ctx = context()
    if action == 'host':
        with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            bank.builder.guards.no_model_owners([])
            host(ctx)
    else:
        if action != 'prepare':
            require(bank.previous.read(ROOT / 'record.json')['host_result']['passed'],
                    'complete and commit the host controls first')
        ctx.main(action)
