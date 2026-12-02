"""Build and exercise the rolling upload on the retained repaired JIT source."""

import fcntl
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_owned_kv_stage_build as parent
import dflash2_prefill_rolling_moe as replay


bank, basis, require = parent.bank, parent.basis, parent.require
KEY = 'dflash2_prefill_rolling_upload_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
TREE = ROOT / 'source'
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
PATCH = '51b1840e22754eb8532cdf254ac711fe45692524'
CHANGED = ('src/prefill/prefill.cpp', 'src/prefill/layer_major.inc', 'src/prefill/moe_window.inc',
           'tests/sycl/expert_bank.cpp')
HEADER = 'include/strata/prefill/expert_rolling_upload.hpp'
WINDOW = 'src/prefill/moe_window.inc'
CENSUS = re.compile(rb'^#if defined\(STRATA_SYCL_PREFILL_ROLLING_CENSUS\)\n(?:(?!#)[^\n]*\n)+#endif\n', re.M)
TARGET = 'sycl_expert_bank_test'
DEVICE = ROOT / 'device'
DEVICE_COMMAND = [str(ROOT / 'build' / TARGET), '--rolling-upload-smoke']
DEVICE_PASS = ('prefill_rolling_upload_fixture PASS prior_reader=checked next_reader=checked '
               'cancel_and_post_submit_exception=checked private_guards=checked')


def fixture_plan():
    checked = replay.checked
    proof = basis.validation.committed(bank.RESULT, (checked.build.TIMING_KEY,))
    reference = bank.previous.read(bank.B / checked.build.TIMING_KEY.replace('_', '-') / 'record.json')
    original = reference['environment_template']
    require(bank.signature(original) == proof['environment_template_sha256']
            and all(original[k] == v for k, v in checked.SAFETY.items()),
            'the measured runtime or safety settings differ')
    environment = {k: original[k] for k in checked.RUNTIME_KEYS}
    environment.update(CUDA_MODULE_LOADING='EAGER', TMPDIR=str(DEVICE / 'tmp'),
                       XDG_CACHE_HOME=str(DEVICE / 'cache'), LD_DEBUG='libs',
                       UR_ENABLE_LAYERS='UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION',
                       UR_LOG_TRACING='level:info;flush:info;output:file,' + str(DEVICE / 'ur.trace'),
                       UR_LOG_VALIDATION='level:warning;flush:warning;output:file,' + str(DEVICE / 'validation.log'))
    return dict(command=DEVICE_COMMAND, environment=environment, boot=proof['boot'], driver=proof['driver'],
                runtime_manifest=proof['runtime_manifest'], probe=proof['native_validation_probe'],
                limits=checked.BUDGET, tiers=['ordered reader', 'cancel before reader', 'post-submit exception'])


def inputs(revision):
    old = bank.previous.read(parent.ROOT / 'record.json')
    compact = bank.builder.compact(old)
    require(replay.reference.build_reference() == old, 'verify the complete retained JIT build')
    evidence = basis.validation.committed(replay.RESULT, (replay.SPLIT_KEY,))
    require(evidence['stage'] == 'closed' and not evidence['active'] and evidence['ownership_closed']
            and evidence['decision']['candidate_eligible']
            and evidence['reference_build'] == bank.signature(compact)
            and evidence['native_source_commit'] == old['native_source_commit'],
            'the rolling upload needs the exact JIT and measured split replay')
    fields, payload, original, base = parent.inputs(old['source_commit'])
    require(bank.stage.hashed(payload) == old['source_files'] == fields['source_files']
            and fields['recipe'] == old['recipe'] and HEADER not in payload, 'recover the original source and recipe')
    archive = parent.observer.parent.overlay
    changes = dict(bank.stage.source.blobs(bank.P, PATCH, (*CHANGED, HEADER)))
    window_preimage = basis.validation.git('show', PATCH + '^:' + WINDOW)
    window_preimage, old_observer_blocks = CENSUS.subn(b'', window_preimage)
    window_body, new_observer_blocks = CENSUS.subn(b'', changes[WINDOW])
    require(old_observer_blocks == new_observer_blocks == 4 and window_preimage == payload[WINDOW],
            'carry only the candidate change across the four census-only blocks')
    projected = {HEADER: changes[HEADER]}
    for name in CHANGED:
        before = payload[name]
        path = parent.ROOT / 'source' / name
        require(path.read_bytes() == before
                and old['actual_inputs']['compiled'][str(path)] == old['source_files'][name],
                'the compiled preimage differs for ' + name)
        if name == WINDOW:
            after = window_body
        else:
            after = archive.merge_delta(before, name, PATCH + '^', PATCH)
            require(archive.merge_delta(after, name, PATCH, PATCH + '^') == before,
                    'the change does not reverse on the retained source for ' + name)
        require(after != before, 'the measured projection did not change ' + name)
        projected[name] = after
    payload.update(projected)
    hashes = bank.stage.hashed(projected)
    require(bank.stage.hashed(payload) == old['source_files'] | hashes, 'unexpected native source change')
    controls = dict(bank.stage.source.blobs(bank.P, revision, (
        THIS, replay.THIS, 'tools/sycl/engine_once.py', 'tools/sycl/ur_validation.py', *changes)))
    require(all((bank.P / name).read_bytes() == raw for name, raw in controls.items())
            and all(controls[name] == raw for name, raw in changes.items()), 'commit the exact build and test inputs')
    recipe = old['recipe']
    prior, current = str(parent.ROOT), str(ROOT)
    configure = [part.replace(prior, current) for part in recipe['configure']]
    require(configure[2:5] == [str(TREE), '-B', str(ROOT / 'build')]
            and TARGET in recipe['targets'] and '-DSTRATA_SYCL_PREFILL_NATIVE_COPY=ON' in configure,
            'rebuild the exact SYCL image with the native transport and device fixture')
    fields.update(source_commit=revision, native_source_commit=PATCH, overlay_commit=PATCH,
                  native_deltas=[*old['native_deltas'], PATCH], source_files=old['source_files'] | hashes,
                  overlays=fields['overlays'] | hashes, controller_sources=fields['controller_sources'] |
                  bank.stage.hashed(controls), device_plan=fixture_plan(),
                  recipe=dict(configure=configure, targets=recipe['targets'],
                              environment={k: v.replace(prior, current) for k, v in recipe['environment'].items()}))
    return fields, payload, original, base


def context():
    ctx = parent.context()
    ctx.KEY, ctx.ROOT, ctx.TREE, ctx.inputs = KEY, ROOT, TREE, inputs
    ctx.OVERLAYS = tuple(dict.fromkeys((*ctx.OVERLAYS, *CHANGED, HEADER)))

    def prepare():
        require(not ROOT.exists() and KEY not in basis.validation.committed(bank.RESULT)
                and not (replay.B / 'dflash2-prefill-two-pass-aot-native-v1' / 'build').exists(),
                'require an unused candidate output and a retired AOT generation')
        revision = basis.validation.git('rev-parse', 'HEAD').decode().strip()
        row, payload, _, _ = ctx.inputs(revision)
        ROOT.mkdir(mode=0o700)
        for name in ('owned', 'tmp', 'cache'):
            (ROOT / name).mkdir(mode=0o700)
        for name, raw in payload.items():
            path = TREE / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        row.update(stage='prepared', commands=[], active=False, passed=False, complete=False,
                   ownership_closed=True, scope='Full JIT rebuild for early release in two-piece prefill experts.',
                   retention='Keep the two existing phase references and this bounded candidate through the '
                             'device, route and matched model gates. Review at the first failed gate.')
        ctx.check(row, committed=False)
        ctx.save(row)

    ctx.prepare = prepare
    return ctx


def device(ctx):
    checked = replay.checked
    validation = replay.validation
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        checked.guards.no_model_owners([])
        row = bank.previous.read(ROOT / 'record.json')
        ctx.check(row)
        plan = row['device_plan']
        binary = row['binaries'][TARGET]
        require(row['stage'] == 'built' and row['ownership_closed'] and not row['active']
                and not DEVICE.exists() and 'device_result' not in row
                and plan == fixture_plan() and binary['path'] == plan['command'][0]
                and bank.sha(binary['path']) == binary['sha256']
                and bank.sha(plan['runtime_manifest']['path']) == plan['runtime_manifest']['sha256']
                and checked.BOOT.read_text().strip() == plan['boot']
                and checked.guards.driver_guard() == plan['driver'], 'device build, runtime or previous state differs')
        for name in ('tmp', 'cache'):
            (DEVICE / name).mkdir(mode=0o700, parents=True)
        environment = checked.engine_once.native_environment({'native_validation_probe': plan['probe']},
                                                             plan['environment'])
        cursor_text = subprocess.check_output(
            ['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'], text=True, timeout=15)
        cursor, = re.findall(r'^-- cursor: (.+)$', cursor_text, re.M)
        owner = checked.supervision.Owner(DEVICE / 'owned',
            lambda: bank.stage.write(DEVICE / 'ownership.json', owner.commands))
        result = dict(binary=binary, host_probe_accepted=False)
        try:
            entry, out, err = owner.run('rolling-upload', plan['command'], environment, TREE, **plan['limits'])
            require(checked.supervision.closed(entry) and entry['exit_code'] == 0, 'rolling upload device process failed')
            stderr = err.read_text()
            preload = validation.preload_evidence(stderr, entry['pid'])
            providers = bank.previous.read(Path(plan['runtime_manifest']['path']))
            providers[str(Path(plan['probe']['library']['path']).resolve())] = plan['probe']['library']['sha256']
            loaded = {str(Path(p).resolve()) for p in re.findall(r'^\s*\d+:\s+calling init:\s*(/[^\n]+)$', stderr, re.M)}
            require(Path(preload['loader']).resolve() == Path(plan['probe']['loader']['path']).resolve()
                    and {str(Path(p).resolve()) for p in (checked.SYCL, checked.NEO,
                         plan['environment']['UR_ADAPTERS_FORCE_LOAD'])} <= loaded
                    and all(bank.sha(p) == providers.get(p) for p in loaded), 'device runtime changed')
            require(out.read_text().strip() == DEVICE_PASS and not (DEVICE / 'validation.log').read_bytes(),
                    'rolling upload checks or validation warnings differ')
            result.update(host_probe_accepted=True, checks=plan['tiers'])
        except Exception as err:
            result['error'] = str(err)
        finally:
            validation.finish(result, owner, cursor, plan['boot'])
            result['passed'] = result['passed'] and result.get('driver_after') == plan['driver']
            row['device_result'] = result
            ctx.builder.ROOT, ctx.builder.KEY = ROOT, KEY
            ctx.save(row)
        require(result['passed'], 'rolling upload fixture failed: ' + str(result))
        print(DEVICE_PASS, flush=True)


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and
            action in ('prepare', 'configure', 'compile', 'device'), 'use the pinned interpreter and one build stage')
    ctx = context()
    if action == 'device':
        device(ctx)
    else:
        ctx.main(action)
