"""Build a diagnostic-only copy of the pinned PTI collector with module metadata."""

import fcntl
import json
from pathlib import Path
import shutil
import sys

import current_pti_admission as admission

tool = admission.pti
P, B, RESULT = tool.P, tool.B, admission.RESULT
KEY = 'unitrace_module_metadata_collector_v1'
ROOT = B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(P)
CALLBACKS = THIS.with_name('module_metadata_callbacks.hpp')
ANCHORS = {
    'zeModuleCreate': 'StrataModuleCreated(params, result, start_time_host, end_time_host)',
    'zeModuleDestroy': 'StrataModuleDestroyed(params, result)',
    'zeKernelCreate': 'StrataKernelCreated(params, result)',
}
BUDGET = dict(wall=240, cpu=240, rss_cap=8 << 30, text_cap=4 << 20,
              file_cap=48 << 20, total_cap=96 << 20)
require, digest = admission.require, admission.digest


def inject(original, members):
    fragments = []
    following = original
    for api, call in ANCHORS.items():
        signature = f'static void {api}OnExit('.encode()
        require(following.count(signature) == 1, f'one pinned {api} callback required')
        preceding, following = following.split(signature, 1)
        body, following = following.split(b'\n}\n', 1)
        anchor = b'  uint64_t time;\n'
        require(body.count(anchor) == 1 and body.index(b'if (start_time_host == 0)') < body.index(anchor),
                f'{api} callback timestamp preimage differs')
        record = f'  collector->{call};\n'.encode()
        fragments.extend((preceding, signature, body.replace(anchor, record + anchor, 1), b'\n}\n'))
    return members + b'\n' + b''.join(fragments) + following


def pins(revision):
    tracked = tool.git(P, 'ls-tree', '-r', '--name-only', revision, '--', 'tools/sycl').decode().splitlines()
    names = [name for name in tracked if name.endswith('.py')]
    names.extend((str(CALLBACKS), 'AGENTS.md', 'docs/ARTIFACT_RETENTION.md'))
    require(str(THIS) in names, 'commit the collector controller before preparing')
    values = {}
    for name in names:
        data = (P / name).read_bytes()
        require(data == admission.blob(P, revision, str(name)), f'commit exact collector input {name}')
        values[str(name)] = tool.sha(data)
    return values


def inputs(container, revision):
    original = admission.verify_tools(container)
    indexed = container['unitrace_indexed_collector']
    native = Path(original['artifacts']['libunitrace_tool.so']['path']).parent
    manifest = indexed['compiler_inputs']
    sources = json.loads(Path(manifest['path']).read_bytes())
    tracing, = (f for f in sources if Path(f['path']).name == 'tracing.gen')
    preimage = Path(tracing['path']).read_bytes()
    require(tool.sha(preimage) == tracing['sha256'], 'pinned PTI callback preimage differs')
    generated = {name: (native / name).read_bytes() for name in indexed['generated_sha256']}
    include = b'#include <chrono>\n'
    require(generated['ze_collector.h'].count(include) == 1, 'collector include preimage differs')
    generated['ze_collector.h'] = generated['ze_collector.h'].replace(include, include + b'#include <cstdio>\n')
    generated['tracing.gen'] = inject(preimage, (P / CALLBACKS).read_bytes())
    command = [str(ROOT / Path(arg).relative_to(native))
               if Path(arg).is_relative_to(native) else arg for arg in indexed['command']]
    require(command[1:3] == ['-I', str(ROOT)] and command[-1] == str(ROOT / 'libunitrace_tool.so'),
            'unexpected original source/include/link order')
    plan = dict(source_commit=revision, source_inputs=pins(revision), original_collector=original,
                original_inputs=manifest, callback_preimage=tracing,
                generated={name: tool.sha(data) for name, data in generated.items()}, command=command,
                environment=dict(indexed['environment'], TMPDIR=str(ROOT / 'tmp')), budgets=BUDGET,
                scope='Retain the pinned PTI source and indexed collector logic. Add three bounded '
                      'descriptor records without driver reentry or device payload inspection.',
                consumer='Same-build 16-case Arc fixture, then localize the longest first-request '
                         'module on the primary prefill path. Keep the original collector for comparison.',
                provenance='Independent local callback member code under repository LICENSE. '
                           'Unchanged surrounding Intel MIT PTI source from the pinned recipe.')
    return plan, generated


def save(row, container):
    record = ROOT / 'record.json'
    record.write_text(json.dumps(row, indent=2) + '\n')
    container[KEY] = row
    RESULT.write_text(json.dumps(container, indent=2, ensure_ascii=False) + '\n')


def prepare(container):
    require(KEY not in container and not ROOT.exists(), 'fresh host-only collector build root required')
    evidence = admission.committed_json(admission.FUSED, P)['dflash2_prefill_module_model_v1']
    calls = evidence['processes'][1]['module_timeline']['intervals']['request_0']['zeModuleCreate']
    require(evidence['stage'] == 'closed' and evidence['passed'] and evidence['ownership_closed']
            and evidence['decision']['warm_observer_gate'] and calls['calls'] == 33
            and calls['interval_union_ns'] == 5672075044, 'require the bracketed first-request timing')
    revision = tool.git(P, 'rev-parse', 'HEAD').decode().strip()
    plan, generated = inputs(container, revision)
    ROOT.mkdir(mode=0o700)
    (ROOT / 'tmp').mkdir(mode=0o700)
    for name, data in generated.items():
        (ROOT / name).write_bytes(data)
    save(dict(plan=plan, stage='prepared', passed=False, active=False, ownership_closed=True), container)


def build(container):
    row = container[KEY]
    plan, generated = inputs(container, row['plan']['source_commit'])
    require(row == json.loads((ROOT / 'record.json').read_bytes())
            and row['stage'] == 'prepared' and row['plan'] == plan
            and all((ROOT / name).read_bytes() == data for name, data in generated.items())
            and not (ROOT / 'execution.json').exists(), 'commit verified build plan before the single launch')
    owner = tool.supervision.Owner(ROOT / 'owned', lambda: (ROOT / 'execution.json').write_text(
        json.dumps(dict(active=bool(owner.active), commands=owner.commands)) + '\n'))
    try:
        command = plan['command']
        sources = [arg for arg in command if arg.endswith('.cc')]
        driver = [arg for arg in command[:command.index(sources[0])] if arg != '-shared']
        manifest = json.loads(Path(plan['original_inputs']['path']).read_bytes())
        allowed = {item['path'] for item in manifest} | {str(ROOT / name) for name in generated}
        consumed = set()
        for index, source in enumerate(sources):
            deps = ROOT / f'deps-{index}.d'
            result, _, _ = owner.run(f'deps-{index}', [
                *driver, '-M', '-MT', 'target', '-MF', str(deps), source
            ], plan['environment'], P, **BUDGET)
            require(tool.supervision.closed(result) and result['exit_code'] == 0,
                    'collector compiler dependency check failed')
            body = deps.read_text().replace('\\\n', ' ').split(':', 1)[1]
            require('\\' not in body, 'unexpected dependency escaping')
            consumed.update(str(Path(name).resolve()) for name in body.split())
        require({str(ROOT / name) for name in generated} <= consumed <= allowed
                and plan['callback_preimage']['path'] not in consumed,
                'unexpected compiler dependency or callback include precedence')
        job, _, _ = owner.run('module-collector', plan['command'], plan['environment'], P, **BUDGET)
        require(tool.supervision.closed(job) and job['exit_code'] == 0, 'metadata collector compile failed')
        require(inputs(container, plan['source_commit']) == (plan, generated), 'build inputs changed during compile')
        launcher = plan['original_collector']['artifacts']['unitrace']
        shutil.copyfile(launcher['path'], ROOT / 'unitrace')
        (ROOT / 'unitrace').chmod(0o700)
        require(digest(ROOT / 'unitrace') == launcher['sha256'], 'copied launcher differs')
        row.update(stage='built', passed=True, artifacts={name: dict(path=str(ROOT / name),
                   sha256=digest(ROOT / name), bytes=(ROOT / name).stat().st_size)
                   for name in ('unitrace', 'libunitrace_tool.so')})
    except Exception as error:
        row.update(stage='failed', passed=False, error=repr(error))
    finally:
        row.update(active=bool(owner.active),
                   ownership_closed=owner.active is None and all(tool.supervision.closed(j) for j in owner.commands))
        save(row, container)
    require(row['passed'] and row['ownership_closed'], row.get('error', 'collector ownership remains open'))


if __name__ == '__main__':
    require(sys.executable == admission.HOST_CHECK['unit_command'][0]
            and len(sys.argv) == 2 and sys.argv[1] in ('prepare', 'build'), 'select a pinned collector stage')
    with (B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tool.guards.no_model_owners([])
        container = admission.committed_json(RESULT, P)
        {'prepare': prepare, 'build': build}[sys.argv[1]](container)
