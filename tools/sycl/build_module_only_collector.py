"""Build the sealed PTI descriptor collector with just the module API callbacks."""

import fcntl
import importlib.util
import json
from pathlib import Path
import re
import sys

import build_module_metadata_collector as metadata


tool, admission, require = metadata.tool, metadata.admission, metadata.require
KEY = 'unitrace_module_only_collector_v1'
ROOT = metadata.B / KEY.replace('_', '-')
APIS = ('ModuleCreate', 'ModuleDestroy', 'ModuleDynamicLink', 'KernelCreate')
API_BRANCH = b'  if (options_.api_tracing) {\n'
KERNEL_BRANCH = b'  else if (options_.kernel_tracing) {\n'
REGISTER = re.compile(
    rb'^    if \(ZeLoader::get\(\)\.zelTracer(\w+)RegisterCallback_ != nullptr\) \{\n'
    rb'.*?^    \}\n', re.M | re.S)


def module_only(source):
    anchor = b'void EnableTracing(zel_tracer_handle_t tracer) {\n'
    require(source.count(anchor) == 1, 'expected one Level Zero callback registration function')
    head, registrations = source.split(anchor, 1)
    require(registrations.count(KERNEL_BRANCH) == 1, 'unexpected kernel callback registration branch')
    api, kernel = registrations.split(KERNEL_BRANCH, 1)
    require(api.count(API_BRANCH) == 1, 'unexpected host callback registration branch')
    before, body = api.split(API_BRANCH, 1)
    end = b'  }\n'
    require(body.endswith(end), 'unexpected host registration terminator')
    body = body[:-len(end)]
    blocks = list(REGISTER.finditer(body))
    require(b''.join(block[0] for block in blocks) == body,
            'the pinned branch contains unrecognized callback registration code')
    wanted = {name.encode() for name in APIS}
    selected = [block for block in blocks if block[1] in wanted]
    require(len(selected) == len(wanted) and {block[1] for block in selected} == wanted,
            'require one registration pair for each module API')
    for block in selected:
        for when, handler in ((b'PROLOGUE', b'Enter'), (b'EPILOGUE', b'Exit')):
            suffix = b'ZEL_REGISTER_' + when + b', ze' + block[1] + b'On' + handler + b');'
            require(block[0].count(suffix) == 1, 'callback entry or exit preimage changed')
    return b''.join((head, anchor, before, API_BRANCH, *(block[0] for block in selected),
                     end, KERNEL_BRANCH, kernel))


def inputs(container, revision):
    original = container[metadata.KEY]
    require(original == json.loads((metadata.ROOT / 'record.json').read_bytes())
            and original['stage'] == 'built' and original['passed']
            and original['ownership_closed'] and not original['active'],
            'require the original sealed descriptor collector')
    plan = dict(original['plan'])
    generated = {name: (metadata.ROOT / name).read_bytes() for name in plan['generated']}
    require({name: tool.sha(data) for name, data in generated.items()} == plan['generated']
            and all(tool.sha(admission.blob(metadata.P, plan['source_commit'], name)) == digest
                    for name, digest in plan['source_inputs'].items())
            and admission.verify_tools(container) == plan['original_collector']
            and all(metadata.digest(item['path']) == item['sha256']
                    for item in (*original['artifacts'].values(), plan['callback_preimage'], plan['original_inputs'])),
            'original collector sources or artifacts changed')
    generated['tracing.gen'] = module_only(generated['tracing.gen'])
    old, new = str(metadata.ROOT), str(ROOT)
    plan.update(source_commit=revision, source_inputs=metadata.pins(revision),
                generated={name: tool.sha(data) for name, data in generated.items()},
                command=[arg.replace(old, new) for arg in plan['command']],
                environment={key: value.replace(old, new) for key, value in plan['environment'].items()},
                api_callbacks=list(APIS), reference_collector_sha256=original['artifacts']['libunitrace_tool.so']['sha256'],
                scope='Keep the sealed PTI descriptor and clock paths. In host API tracing, register only '
                      'module creation, destruction, dynamic link and kernel creation.',
                consumer='Qualify the filtered collector on the repaired 16-case Arc fixture before any model run.')
    require(plan['command'][-1] == new + '/libunitrace_tool.so'
            and plan['environment']['TMPDIR'] == new + '/tmp', 'unexpected collector recipe relocation')
    return plan, generated


def built(container):
    row = container[KEY]
    require(row == json.loads((ROOT / 'record.json').read_bytes())
            and row['stage'] == 'built' and row['passed'] and row['ownership_closed'] and not row['active'],
            'complete and commit the filtered collector build')
    plan, generated = inputs(container, row['plan']['source_commit'])
    require(plan == row['plan']
            and all((ROOT / name).read_bytes() == data for name, data in generated.items())
            and all(metadata.digest(item['path']) == item['sha256'] and Path(item['path']).stat().st_size == item['bytes']
                    for item in row['artifacts'].values()), 'filtered collector recipe or artifacts changed')
    return row


def prepare(ctx, container):
    require(KEY not in container and not ROOT.exists(), 'fresh module-only collector build required')
    revision = tool.git(metadata.P, 'rev-parse', 'HEAD').decode().strip()
    plan, generated = inputs(container, revision)
    ROOT.mkdir(mode=0o700)
    (ROOT / 'tmp').mkdir(mode=0o700)
    for name, data in generated.items():
        (ROOT / name).write_bytes(data)
    ctx.save(dict(plan=plan, stage='prepared', passed=False, active=False, ownership_closed=True), container)


def main(action):
    require(sys.executable == admission.HOST_CHECK['unit_command'][0]
            and action in ('prepare', 'build'), 'select a pinned collector stage')
    module = importlib.util.spec_from_file_location('module_only_builder', metadata.__file__)
    ctx = importlib.util.module_from_spec(module)
    module.loader.exec_module(ctx)
    ctx.KEY, ctx.ROOT, ctx.inputs = KEY, ROOT, inputs
    with (metadata.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tool.guards.no_model_owners([])
        container = admission.committed_json(metadata.RESULT, metadata.P)
        if action == 'prepare':
            prepare(ctx, container)
        else:
            ctx.build(container)


if __name__ == '__main__':
    action, = sys.argv[1:]
    main(action)
