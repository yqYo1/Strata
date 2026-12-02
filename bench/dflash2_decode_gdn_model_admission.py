"""Check phase dispatch, accepted-prefix state, and graph lifetime on Arc."""

import fcntl
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
import dflash2_decode_gdn_model_build as build
import dflash2_prefill_dual_aot_continuation as prior
import dflash2_primary_checks as fixtures
import dflash2_v2_model as model
from ab_engine import PROMPTS
from check_dflash2_model import request_ids
from engine_once import native_environment
from run_q6_columns import validation_log


bank, builder, validation, source, require = build.bank, build.builder, build.validation, build.source, build.require
KEY = 'dflash2_decode_gdn_model_admission_v2'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORDER = ('fixture', '0', '1')
SELECTOR = 'STRATA_SYCL_DECODE_GDN_STATE_COMMIT'
AUDIT = 'STRATA_SYCL_DECODE_GDN_COMMIT_AUDIT'
COMMIT_CLOCKS = 'STRATA_SYCL_DECODE_GDN_COMMIT_CLOCKS'
SEGMENT_CLOCKS = 'STRATA_SYCL_DECODE_SEGMENT_CLOCK_REQUEST'
FIXTURE_PASS = 'commit_phase_fixture_status=PASS launches=8 clocks=8 retire_recapture=1'
CAPTURE = 'strata verify: captured decode GDN state-only commit'
REQUEST_HASHES = (
    '91251cb2e68ad9ba68e3e897b7f8b76cd7a7ead9c6acc6459b26936111f060a3',
    'a146499755ed4cd280b677e4b68c8d86dc4231007824c07ca247a37ffc6e9ee4',
)
COMMIT = re.compile(r'^strata verify: GDN commit phase=(prompt|decode) update=(reference|state-only)'
                    r' pos=(\d+) width=(\d+) keep=(\d+)$', re.M)
FOOTER = re.compile(r'^strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in .*?, '
                    r'(\d+) generated in .*?, drafts accepted (\d+) of (\d+), \d+ checkpoints$', re.M)
STATE = re.compile(r'^strata serve: STATE_HASH L=.*$', re.M)
PLAN = dict(order=list(ORDER), prefill_image='control', requests=[[74, 24], [82, 32]],
            scope='One graph fixture and two independent native processes. Check actual submitted commits, '
                  'continued prefix extent, final active state and draft work on the same frozen requests.',
            trace='Require one qualified pre-main null-platform rejection in the traced fixture. '
                  'Require zero traced errors in the untraced native cases.',
            stop='Stop on invalid scope, graph routing, state parity, provider, validation or ownership. '
                 'This admission is separate from context/recovery and sustained timing.')


def fixed_requests(tokenizer):
    inputs = [request_ids(tokenizer, PROMPTS[0])['ids'], request_ids(tokenizer)['ids']]
    require([len(ids) for ids in inputs] == [case[0] for case in PLAN['requests']],
            'the native thinking prompt extents changed')
    requests = [dict(ids=ids, generated=n, wire_sha256=model.restore.signature_bytes(model.wire(ids, n)))
                for ids, (_, n) in zip(inputs, PLAN['requests'], strict=True)]
    require(tuple(req['wire_sha256'] for req in requests) == REQUEST_HASHES, 'the committed native requests changed')
    return requests


def measured_profile(ref):
    args = ref['validated_dflash2_args']
    require(args.count('--expert-profile') == 1, 'require one measured expert ranking')
    path = Path(args[args.index('--expert-profile') + 1])
    digest = ref['sources']['data/expert-profile.bin']
    require(path.is_absolute() and path.is_file() and bank.sha(path) == digest
            and bank.sha(bank.P / 'data/expert-profile.bin') == digest,
            'the original model launch ranking changed')
    return dict(path=str(path), sha256=digest)


def checked_reference(row):
    ref = bank.previous.read(prior.ROOT / 'record.json')
    require(prior.experiment().compact(ref) == validation.committed(bank.RESULT, (prior.KEY,))
            and not ref['active'] and ref['ownership_closed'] and ref['stage'] in ('closed', 'failed')
            and ref['binary'] == row['base_binary'] and ref['native_build_sha256'] == row['base_build_sha256']
            and ref['boot'] == fixtures.BOOT.read_text().strip()
            and ref['driver'] == row['driver'] == builder.guards.driver_guard()
            and len(ref['processes']) and ref['processes'][0]['complete'] and ref['processes'][0]['passed'],
            'require the frozen measured launch settings and a closed serialized comparison')
    runtime = ref['runtime_manifest']
    providers = bank.previous.read(Path(runtime['path']))
    require(bank.sha(runtime['path']) == runtime['sha256'] and len(providers) == runtime['files']
            and all(bank.sha(path) == digest for path, digest in providers.items())
            and all(bank.sha(path) == digest for path, digest in ref['dflash2_assets'].items()),
            'provider or DFlash2 weights changed')
    model.basis.comparison.shared.models.model_pins(ref['configuration'], ref['model_assets'], full=False)
    return dict(ref, expert_profile=measured_profile(ref))


def inputs(revision):
    row = bank.previous.read(build.ROOT / 'record.json')
    original = build.check(row)
    require(prior.context.closed(row, 'built'), 'finish the coherent Arc build before admission')
    ref = checked_reference(row)
    reference_context = prior.experiment()
    planned_control = ref['plans'][0]
    require(planned_control['arm'] == PLAN['prefill_image']
            and bank.signature(reference_context.environment(ref, planned_control)) == planned_control['environment_sha256'],
            'the inherited launch environment differs from the measured JIT control')
    fixture = fixtures.parameters(row, original['native_validation_probe'])
    require(all(fixture[k] == ref[k] for k in ('driver', 'boot', 'runtime_manifest', 'native_validation_probe')),
            'fixture and model validation providers differ')
    requests = fixed_requests(Path(ref['configuration']['tokenizer']))
    controls = source.pin(bank.P, (THIS, build.THIS, prior.THIS, fixtures.THIS, model.THIS,
                                   *model.SOURCES, 'bench/sycl/decode_profile_generation.py',
                                   'tools/ab_engine.py', 'tools/sycl/run_q6_columns.py',
                                   *bank.basis.POLICIES))['source_sha256']
    require(bank.stage.hashed(dict(source.blobs(bank.P, revision, controls))) == controls,
            'admission controller or request input changed')
    cases, environments = {}, {}
    for index, label in enumerate(ORDER):
        path = ROOT / label
        if label == 'fixture':
            env = dict(fixture['environment'])
            artifact = row['binaries'][build.FIXTURE]
            args = ['--commit-phase']
            limits = bank.device.SMALL
        else:
            env = reference_context.environment(ref, dict(root=str(path), index=index, arm=PLAN['prefill_image']))
            require(not any(key in env for key in (SELECTOR, AUDIT, COMMIT_CLOCKS, SEGMENT_CLOCKS)),
                    'unexpected inherited GDN admission selector or observer')
            env = native_environment(ref, env)
            env.update({SELECTOR: label, AUDIT: '1', 'STRATA_TRACE': '1', 'STRATA_STATE_HASH': '1', 'LD_DEBUG': 'libs',
                        'UR_ENABLE_LAYERS': 'UR_LAYER_PARAMETER_VALIDATION'})
            env.pop('UR_LOG_TRACING', None)
            artifact = row['binaries']['strata']
            args = ['--serve', *ref['validated_dflash2_args']]
            limits = dict(model.LIMITS)
        env.update(TMPDIR=str(path / 'tmp'), XDG_CACHE_HOME=str(path / 'cache'),
                   UR_LOG_VALIDATION=f'level:warning;flush:warning;output:file,{path/"validation.log"}')
        cases[label] = dict(artifact=artifact, command=[artifact['path'], *args], limits=limits,
                            environment_sha256=bank.signature(env))
        environments[label] = env
    normalized = [{k: v.replace(str(ROOT / label), '<process>') for k, v in environments[label].items()
                   if k != SELECTOR} for label in ORDER[1:]]
    require(normalized[0] == normalized[1], 'another native setting differs between admission arms')
    return dict(source_commit=revision, source_inputs_sha256=bank.signature(controls),
                build_sha256=bank.signature(builder.compact(row)), native_source_commit=row['native_source_commit'],
                runtime_manifest=ref['runtime_manifest'], boot=ref['boot'], driver=ref['driver'],
                expert_profile=ref['expert_profile'],
                plan=PLAN, requests=requests, cases=cases,
                reference_launch_sha256=bank.signature(ref['plans'])), environments, ref


def inspect_requests(text, label, requests):
    outcomes = []
    cursor = 0
    footers = list(FOOTER.finditer(text))
    require(len(footers) == len(requests) and text.count(CAPTURE) == int(label == '1'),
            'missing native footer or unexpected state-only graph capture')
    for footer, request in zip(footers, requests, strict=True):
        frame = text[cursor:footer.start()]
        cursor = footer.end()
        prompt, reused, read, generated, accepted, offered = map(int, footer.groups())
        require((prompt, reused, read, generated, accepted, offered) ==
                (request['prompt'], 0, request['prompt'], request['generated'], request['accepted'], request['offered']),
                'client and native work differ')
        rows = [(phase, mode, int(pos), int(width), int(keep)) for phase, mode, pos, width, keep
                in COMMIT.findall(frame)]
        require(len(rows) == frame.count('strata verify: GDN commit '), 'malformed submitted commit evidence')
        position, kept, proposed = 0, 0, 0
        decoding = False
        for phase, mode, pos, width, keep in rows:
            require(pos == position and 1 <= keep <= width <= 4, 'gap or invalid accepted prefix in committed state')
            if phase == 'prompt':
                require(not decoding and mode == 'reference' and keep == width, 'prompt used the decode update')
            else:
                require((decoding or pos == prompt - 1)
                        and mode == ('state-only' if label == '1' else 'reference'), 'wrong decode commit graph')
                decoding = True
                kept += keep - 1
                proposed += width - 1
            position += keep
        # The final verifier can commit more rows than the output cap exposes.
        require(rows and rows[0][0] == 'prompt' and decoding
                and rows[-1][2] < prompt - 1 + generated <= position
                and (kept, proposed) == (accepted, offered), 'committed positions or draft accounting differ')
        lines = STATE.findall(frame)
        require(len(lines) == 1 and frame.count('strata DFlash2: eager, ') == 1
                and frame.count('strata prefill policy: requested=throughput route=cache-window') == 1,
                'missing active state, DFlash2 or short prefill observation')
        values = dict(re.findall(r'(\w+)=([0-9a-f,-]+)', lines[0]))
        state = {key: values[key] for key in model.restore.ACTIVE_STATE}
        require(int(state['L']) == position, 'native state does not terminate at the submitted prefix')
        work = [(phase, pos, width, keep) for phase, _, pos, width, keep in rows]
        outcomes.append(dict(state=state, commits_sha256=bank.signature(work), windows=len(rows),
                             prompt_windows=sum(phase == 'prompt' for phase, *_ in rows),
                             decode_width_four=sum(phase == 'decode' and width == 4 for phase, _, _, width, _ in rows)))
    require('strata verify: GDN commit ' not in text[cursor:] and all(o['decode_width_four'] > 0 for o in outcomes)
            and any(0 < req['accepted'] < req['offered'] for req in requests),
            'exercise width-four commits and at least one rejected draft')
    return outcomes


def save(row):
    bank.stage.write(ROOT / 'record.json', row)
    data = bank.previous.read(bank.RESULT)
    data[KEY] = row
    bank.stage.write(bank.RESULT, data)


def run(row, label, env, ref):
    path = ROOT / label
    case = row['cases'][label]
    require(not (path / 'execution.json').exists(), 'require a fresh owned process')
    cursor, = [line.removeprefix('-- cursor: ') for line in subprocess.check_output(
        ['journalctl', '-k', '-b', '-n', '0', '--show-cursor', '--no-pager'], text=True, timeout=15).splitlines()
        if line.startswith('-- cursor: ')]
    owner = model.owner_module.Owner(path / 'owned', lambda: bank.stage.write(
        path / 'execution.json', dict(active=bool(owner.active), commands=owner.commands)))
    outcome = dict(host_probe_accepted=False, responses=[])

    def interact(io, _entry):
        info = {}
        while (line := io.line(600)).startswith('INFO '):
            info.update(field.split('=', 1) for field in line.split()[1:])
        require(line == 'READY 262144 stop' and all(info.get(k) == v for k, v in model.INFO.items()),
                'unexpected native context, drafter or placement')
        for req in row['requests']:
            outcome['responses'].append(model.request(io, req['ids'], req['generated']))
        io.send(b'QUIT\n')
        io.exit(90)

    try:
        entry, stdout, stderr = owner.run(label, case['command'], env, bank.P,
                                        interaction=None if label == 'fixture' else interact, **case['limits'])
        outcome['native_exit_code'] = entry['exit_code']
        require(model.owner_module.closed(entry) and entry['exit_code'] == 0, 'native process did not exit normally')
        text = stderr.read_text()
        warnings = path / 'validation.log'
        outcome['validation'] = validation_log(
            text, entry['pid'], ref['native_validation_probe']['loader']['path'], traced=label == 'fixture')
        require((not warnings.exists() or warnings.stat().st_size == 0)
                and not re.search(r'^strata mtp: .*loaded|teardown uncertain', text, re.M),
                'unexpected validation, teardown or drafter')
        outcome['providers'] = bank.device.loaded_providers(text, dict(
            environment=env, native_validation_probe=ref['native_validation_probe'], runtime_manifest=ref['runtime_manifest']))
        if label == 'fixture':
            require(stdout.read_text().splitlines() == [FIXTURE_PASS] and 'urEnqueueCommandBufferExp' in text,
                    'missing synthetic phase and retirement replay')
            outcome['coverage'] = FIXTURE_PASS
        else:
            prior.primary.continuation.standard.profiles.check_profile_startup(
                text, 'original', path=row['expert_profile']['path'])
            outcome['requests'] = inspect_requests(text, label, outcome['responses'])
            if label == ORDER[-1]:
                control = row['outcomes'][ORDER[1]]
                require(all(outcome[key] == control[key] for key in ('responses', 'requests')),
                        'the decode-only update changed active state, output or work')
            model.basis.comparison.shared.models.model_pins(ref['configuration'], ref['model_assets'], full=False)
        outcome['host_probe_accepted'] = True
    except BaseException as error:
        outcome['error'] = repr(error)
    finally:
        validation.finish(outcome, owner, cursor, row['boot'])
        outcome['passed'] &= outcome['driver_after'] == row['driver']
        row['outcomes'][label] = outcome
        complete = outcome['passed'] and label == ORDER[-1]
        row.update(stage='closed' if complete else 'running' if outcome['passed'] else 'failed',
                   complete=complete, passed=complete, ownership_closed=outcome['ownership_closed'],
                   active=bool(owner.active))
        save(row)
    require(outcome['passed'], outcome.get('error') or 'the GDN admission did not pass')


def main(action):
    require(sys.executable == bank.basis.reference.model.PYTHON and action in ('prepare', *ORDER),
            'choose a committed GDN admission stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        if action == 'prepare':
            require(not ROOT.exists() and KEY not in validation.committed(bank.RESULT), 'one fresh admission cohort')
            revision = validation.git('rev-parse', 'HEAD').decode().strip()
            row, _, _ = inputs(revision)
            for label in ORDER:
                for key in ('tmp', 'cache'):
                    (ROOT / label / key).mkdir(mode=0o700, parents=True)
            save(dict(row, stage='prepared', outcomes={}, passed=False, complete=False,
                      ownership_closed=True, active=False))
        else:
            row = bank.previous.read(ROOT / 'record.json')
            pinned, environments, ref = inputs(row['source_commit'])
            require(row == validation.committed(bank.RESULT, (KEY,)) and all(row[k] == v for k, v in pinned.items())
                    and row['ownership_closed'] and not row['active'] and row['stage'] in ('prepared', 'running')
                    and tuple(row['outcomes']) == ORDER[:ORDER.index(action)], 'commit the preceding admission stage')
            run(row, action, environments[action], ref)


if __name__ == '__main__':
    main(*sys.argv[1:])
