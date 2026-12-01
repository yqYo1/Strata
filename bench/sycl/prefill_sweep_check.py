"""Check isolated prefill sweep sources against their retained compile recipes."""
import fcntl
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
import build_prefill_mixed_gather as fixture

bank, require = fixture.bank, fixture.require
CHANGE = '0e7cf81078c69046199af125deef0b8c071a2a2a'
UNIT = 'src/prefill/prefill.cpp'
LAYER = 'src/prefill/layer_major.inc'
PLAN = 'include/strata/prefill/layer_major_plan.hpp'
TEST = 'src/prefill/layer_major_plan_test.cpp'
DECLARATION = 'include/strata/prefill/prefill.hpp'
EXPERT_PLAN = 'include/strata/prefill/expert_bank_plan.hpp'
EXPECTED = {
    LAYER: 'e998c59adcadeb06bf1a1f6435500682a858c877155a1f4c004039b36da476ae',
    PLAN: 'c2c5dd4318a1cdc45546478bfe57a616cf866e56380ccf6edeff6aa9b2d00a33',
    TEST: '70f8ba888d0f740aa3a08525958e66347eab2708d424efe8d2f55e32c4da3f7f',
}
MODE16_BASE = '968e71988953dca3d98037d3b3fec9f903bdfd6f'
MODE16_CHANGES = (
    'b3aa3c2c1bf64e89e0f4560a6ea3cf9ac1c2ad45',
    '9788ddcc7c4fe5d8e4e2f7420935808ce4f056dd',
    '14987fdfcf99ce88613c2eb9b83f794fb0b3f1c7',
)
MODE16_EXPECTED = {
    LAYER: '87f4a36d49663be553602754358af924407903baadbf4c37e5e5076299e3c21c',
    DECLARATION: 'ca449b4ad2098866e75b75a11b1dda567af93a201eea9f97de79ab9eeebd849d',
    EXPERT_PLAN: '8a7a3961eace990d75a9d02e60895d620607a63792b3ee69e62a16e4b78aca25',
    TEST: 'cf2663fd9cd61640a0d2f821b44c17f65d92ba882400e5762d27c43e7cc88134',
}


def project(directory):
    overlay = {}
    for name in (UNIT, *EXPECTED):
        payload = fixture.git_file(bank.INPUT_SOURCE, name)
        require(payload == (fixture.SOURCE / name).read_bytes(), 'measured parent differs: ' + name)
        if name in EXPECTED:
            for key, data in [('original', payload), ('before', fixture.git_file(CHANGE + '^', name)),
                              ('after', fixture.git_file(CHANGE, name))]:
                (directory / key).write_bytes(data)
            payload = subprocess.check_output(['git', 'merge-file', '-p', 'original', 'before', 'after'],
                                              cwd=directory, timeout=30)
            require(hashlib.sha256(payload).hexdigest() == EXPECTED[name], 'unexpected sweep image: ' + name)
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        overlay[str(path)] = hashlib.sha256(payload).hexdigest()
    return overlay


def project_mode16_source(name, payload):
    from official_model_sources import merge_delta

    require(payload == fixture.git_file(MODE16_BASE, name), 'measured mode16 parent differs: ' + name)
    old_decl = b'    bool run_layer_major(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err);\n'
    new_decl = (old_decl.removesuffix(b');\n') +
                b',\n                         bool require_aliased_mode16 = false);\n')
    for change in MODE16_CHANGES:
        before, after = (fixture.git_file(rev, name) for rev in (change + '^', change))
        if before == after:
            continue
        if name == DECLARATION:
            # The baseline has another run_impl signature on the previous
            # line. Replace only the checked run_layer_major declaration.
            require(before.count(old_decl) == payload.count(old_decl) == 1 and
                    before.replace(old_decl, new_decl) == after and new_decl not in payload,
                    'ambiguous run_layer_major declaration')
            updated = payload.replace(old_decl, new_decl)
            restored = updated.replace(new_decl, old_decl)
        else:
            updated = merge_delta(payload, name, change + '^', change)
            restored = merge_delta(updated, name, change, change + '^')
        require(restored == payload, 'the mode16 delta does not reverse: ' + name)
        payload = updated
    require(hashlib.sha256(payload).hexdigest() == MODE16_EXPECTED[name],
            'unexpected projected mode16 source: ' + name)
    return payload


def mode16_projection(directory, source):
    overlay = {}
    for name in (UNIT, *MODE16_EXPECTED):
        payload = (source / name).read_bytes()
        if name in MODE16_EXPECTED:
            payload = project_mode16_source(name, payload)
        else:
            require(payload == fixture.git_file(MODE16_BASE, name), 'measured mode16 parent differs: ' + name)
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        overlay[str(target)] = hashlib.sha256(payload).hexdigest()
    return overlay


def compile_and_run(directory, parent, source_tree, build_tree, overlay, expected, modified):
    external = parent['external_inputs']
    require(fixture.sha(external['path']) == external['sha256'], 'external input list differs')
    known = bank.previous.read(Path(external['path']))
    known.update(parent['actual_inputs']['compiled'])
    known.update(parent['actual_inputs']['links'])
    known.update({str(source_tree / f): h for f, h in parent['source_files'].items()})
    known.update(overlay)
    env = dict(parent['recipe']['environment'], TMPDIR=str(directory), XDG_CACHE_HOME=str(directory))
    units = bank.previous.read(build_tree / 'compile_commands.json')
    obj = directory / 'planner.o'
    for file, target in [(UNIT, 'strata_prefill'), (TEST, 'prefill_layer_major_plan_test')]:
        source = source_tree / file
        unit, = [u for u in units if u['file'] == str(source) and u['output'].startswith('CMakeFiles/' + target + '.dir/')]
        args = shlex.split(unit['command'])
        compiler = args[0]
        require(unit['directory'] == str(build_tree) and args[-4:] == ['-o', unit['output'], '-c', str(source)]
                and fixture.sha(compiler) == known[compiler], 'compiler or original arguments differ')
        flags = args[1:-4]
        require(('-fsycl' in flags) == (file == UNIT) and '-MF' not in flags, 'unexpected compilation mode')
        dep = directory / 'deps.d'
        mode = ['-fsyntax-only'] if file == UNIT else ['-c', '-o', str(obj)]
        cmd = [compiler, '-I' + str(directory / 'include'), '-iquote', str(source.parent), *flags,
               '-MD', '-MF', str(dep), '-MT', 'verified', *mode, str(directory / file)]
        subprocess.run(cmd, cwd=build_tree, env=env, check=True, timeout=240)
        paths = {str((build_tree / p).resolve()) for p in
                 shlex.split(dep.read_text().replace('\\\n', ' ').split(':', 1)[1])}
        consumed = {str(directory / n) for n in expected[file]}
        require(paths & overlay.keys() == consumed and all(str(source_tree / n) not in paths for n in modified)
                and all(known.get(p) == fixture.sha(p) for p in paths), 'unexpected compiler dependencies')
        print(f'{target}: {len(paths)} verified compiler inputs', flush=True)
    # Use the original host link command and replace only this test object and destination.
    link = shlex.split(subprocess.check_output(['/usr/bin/ninja', '-t', 'commands', target],
                                               cwd=build_tree, text=True, timeout=20).splitlines()[-1])
    require(link[:3] == [':', '&&', compiler] and link[-5:] == [unit['output'], '-o', target, '&&', ':']
            and '-Wl,-t' in link, 'unexpected host planner link')
    exe = directory / target
    linked = subprocess.check_output([*link[2:-5], str(obj), '-o', str(exe)], cwd=build_tree,
                                     env=env, timeout=90, text=True)
    inputs = [str((build_tree / line.strip()).resolve()) for line in linked.splitlines() if line.strip()]
    require(str(obj) in inputs and all(p == str(obj) or known.get(p) == fixture.sha(p) for p in inputs),
            'host link used an unknown input')
    digest = fixture.sha(exe)
    require(os.access(exe, os.X_OK) and len(digest) == 64, 'planner executable missing')
    subprocess.run([str(exe)], cwd=directory, env=env, check=True, timeout=30)
    require(fixture.sha(exe) == digest, 'planner executable changed')
    return digest


def check(directory, action='check'):
    helpers = [Path(__file__).resolve(), Path(fixture.__file__).resolve()]
    if action == 'check':
        parent = bank.previous.read(bank.ROOT / 'record.json')
        bank.check(parent)
        tree, build = fixture.SOURCE, fixture.BUILD
        overlay = project(directory)
        expected = {UNIT: (UNIT, PLAN, LAYER), TEST: (TEST, PLAN)}
        modified = EXPECTED
    else:
        sys.path.insert(0, str(bank.P / 'bench'))
        import dflash2_primary_retained as reference
        import official_model_sources

        require(sys.executable == reference.basis.reference.model.PYTHON, 'use the retained Python interpreter')
        controls = reference.bank.stage.source.pin(bank.P, (
            'bench/sycl', 'tools/sycl', 'bench/dflash2_primary_retained.py',
            'bench/dflash2_primary_prefill_speed.py', 'bench/dflash2_primary_context.py',
            'bench/dflash2_primary_checks.py', 'data/expert-profile.bin', *reference.basis.POLICIES))
        print('Mode16 host controls at ' + controls['revision'] + ' SHA-256 ' + controls['aggregate_sha256'],
              flush=True)
        reference.baseline()
        root = reference.PRIMARY.ROOT
        parent = bank.previous.read(root / 'record.json')
        require(parent['native_source_commit'] == MODE16_BASE, 'preserve the pinned mode16 foundation')
        helpers.extend(Path(module.__file__).resolve() for module in (reference, official_model_sources))
        tree, build = root / 'source', root / 'build'
        overlay = mode16_projection(directory, tree)
        expected = {UNIT: (UNIT, LAYER, DECLARATION, EXPERT_PLAN), TEST: (TEST, EXPERT_PLAN)}
        modified = MODE16_EXPECTED
    for script in helpers:
        require(script.read_bytes() == fixture.git_file('HEAD', str(script.relative_to(bank.P))),
                'commit sweep qualification inputs first')
    digest = compile_and_run(directory, parent, tree, build, overlay, expected, modified)
    result = ('Planner passed from 98305 through 262144 rows' if action == 'check'
              else 'Mode16 two-pass admission and interruption tests passed')
    print(result + '; executable SHA-256 ' + digest)


if __name__ == '__main__':
    require(sys.argv[1:] in (['check'], ['check-two-mode16']), 'use check or check-two-mode16')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        with tempfile.TemporaryDirectory(prefix='prefill-sweep-', dir=bank.B) as root:
            check(Path(root), sys.argv[1])
