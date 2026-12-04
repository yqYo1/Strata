"""Exercise physical capacity and restored decode on the speed-screened build."""

import fcntl
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_decode_cpu_top5_context as stock
import dflash2_decode_kv_compact_long_trial as speed


bank, physical, prior, aligned, require = stock.bank, stock.physical, stock.prior, stock.aligned, stock.require
SPEED_REVISION = 'ec73f43afc7176391e5b8c3c9260b4041e0d08a9'
KEY = 'dflash2_decode_kv_compact_long_context_v1'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('fresh-compact', 'parked-scalar', 'parked-compact')
RESTORE_OUTPUTS = 16
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
PLAN = dict(
    scope='One fresh full fill on compact and two independent parked full-image cases on the same build.',
    criteria='Commit slot 262144 with zero output and checked retirement. Restore the full RAM image, '
             'resume at the original checkpoint and match output, target state, route and work against scalar. '
             'Require actual compact width-four replays on the restored continuation only.',
    stop='Stop at the first failed input, runtime, state, route, ownership or fault check.',
    restore_output_limit=RESTORE_OUTPUTS,
)


def measured():
    row = speed.validation.committed(bank.RESULT, (speed.SPEED,))
    require(row == bank.previous.historic(SPEED_REVISION, speed.SPEED)
            and row['stage'] == 'closed' and row['complete'] and row['passed']
            and row['ownership_closed'] and not row['active']
            and tuple(p['arm'] for p in row['processes']) == speed.SPEED_ORDER
            and all(p['passed'] and p['ownership_closed'] and not p['fresh_faults'] for p in row['processes'])
            and row['decision']['eligible_for_qualification'] and not row['decision']['adopted'],
            'require the exact closed and eligible six-process comparison')
    return row


def replay_evidence(log, selection, responses):
    headers = list(re.finditer(speed.primary.footer.HEADER, log, re.M))
    require(len(headers) == len(responses)
            and log.count('strata serve: KV_COMPACT_WINDOWS') == len(headers)
            and log.count('strata serve: KV_COMPACT_REPLAYS') == len(headers), 'missing or extra replay footer')
    spans = [header.start() for header in headers] + [len(log)]
    evidence = {}
    for index, (header, (label, response)) in enumerate(zip(headers, responses.items(), strict=True)):
        extent = response['prompt']
        reused = response['reused']
        require(tuple(map(int, header.groups()[:3])) == (extent, reused, extent - reused), 'unexpected request extent')
        footer = log[header.end():spans[index + 1]]
        width4, = map(int, speed.trial.WINDOWS.findall(footer))
        compact, = map(int, speed.REPLAYS.findall(footer))
        work, = re.findall(speed.primary.footer.COPY, footer, re.M)
        restored = label == 'restore-full'
        require((not restored or width4 > 0) and (label != 'fill' or width4 == 0)
                and compact == (width4 if restored and selection == 'compact' else 0),
                'unexpected width-four replay selection: ' + label)
        evidence[label] = dict(width4=width4, compact=compact, expert_work=list(map(int, work)))
    return evidence


def experiment():
    ctx = physical.experiment()
    original, plans, outcomes, context_sha = stock.stock_reference()
    reference = measured()
    base_requests, base_plan, base_command = ctx.requests, ctx.case_plan, ctx.command

    def runtime():
        base, native = speed.native()
        identity = base['native_build_sha256']
        shared = ('boot', 'driver', 'runtime_manifest', 'native_validation_probe', 'dflash2_assets', 'python_selected')
        require(all(base[k] == reference[k] for k in ('binary', 'native_source_commit', 'native_build_sha256', *shared))
                and all(reference[k] == original[k] for k in shared)
                and base['model_assets'] == original['model_assets']
                and native['base_binary'] == original['binary'] and native['base_build_sha256'] == original['build_sha256'],
                'require the screened executable and the qualified context settings from its build base')
        return native, dict(original, compact_speed_sha256=bank.signature(reference), stock_context_sha256=context_sha,
                            context_plan=PLAN), identity

    def environment(row, case):
        shape, selection = case['arm'].split('-')

        def jit_settings(root):
            return dict(physical.environment(row, dict(case, root=root)),
                        **{physical.KV_REUSE: '1', aligned.reader.INPUT: '1', prior.timing.PAIRED_ENV_SELECTOR: '0'})

        original_case = plans[shape]
        require(bank.signature(jit_settings(original_case['root'])) == original_case['environment_sha256'],
                'the pinned JIT context settings changed')
        env = jit_settings(case['root'])
        require(speed.trial.FLAG not in env, 'unexpected inherited KV planner selection')
        return dict(env, **{speed.trial.FLAG: 'long' if selection == 'compact' else '0'})

    def requests(arm):
        shape, _ = arm.split('-')
        for label, wire, expected in base_requests(shape):
            if label == 'restore-full':
                require(shape == 'parked' and wire.startswith(b'GEN 1 ') and expected[1] == 1,
                        'the original restored continuation changed')
                wire = f'GEN {RESTORE_OUTPUTS} '.encode() + wire[len(b'GEN 1 '):]
                expected = (expected[0], RESTORE_OUTPUTS, expected[2])
            yield label, wire, expected

    def case_plan(row, arm):
        shape, _ = arm.split('-')
        case = base_plan(row, arm)
        sealed = plans[shape]
        require(case['command'][1:] == sealed['command'][1:], 'the qualified context CLI settings changed')
        for base, actual, old in zip(base_requests(shape), case['requests'], sealed['requests'], strict=True):
            label, wire, expected = base
            require(old == dict(label=label, wire_bytes=len(wire), sha256=physical.restore.signature_bytes(wire),
                                expected=list(expected) if isinstance(expected, tuple) else expected),
                    'the archived physical fixture changed')
            require(label == 'restore-full' or actual == old, 'an unrelated context request changed')
        return case

    def exchange(io, arm, frozen, vocab):
        physical.terminal.ready(io)
        return physical.terminal.exchange(io, arm, frozen, vocab, selected=requests(arm))

    def inspect(log, arm, responses, previous, pid, probe):
        shape, selection = arm.split('-')
        result = physical.inspect(log, shape, responses, outcomes, pid, probe)
        expected = outcomes[shape]
        windows = aligned.input_windows(log, aligned.SPANS[shape], borrow=True)
        require(windows == expected['attention_input'] and aligned.kv_work(result) == aligned.kv_work(expected),
                'checked context placement or KV work changed')
        prior.timing.check_image(log, 'control', len(windows))
        actual = physical.parity_fields(result)['requests']
        controls = physical.parity_fields(expected)['requests']
        require(actual.keys() == controls.keys() and all(actual[k] == controls[k] for k in actual if k != 'restore-full')
                and int(actual['fill']['state']['L']) == physical.CAPACITY and actual['fill']['generated'] == 0,
                'final physical slot, anchor or recovery request changed')
        replays = replay_evidence(log, selection, actual)
        if shape == 'parked':
            restored = actual['restore-full']
            require(all(restored[k] == controls['restore-full'][k] for k in ('prompt', 'reused', 'publications', 'snapshot')),
                    'the restored input, RAM image or suffix publication changed')
            if selection == 'compact':
                control = previous['parked-scalar']
                require(control['passed'] and actual == physical.parity_fields(control)['requests']
                        and all(a[k] == control['replays'][label][k]
                                for label, a in replays.items() for k in ('width4', 'expert_work')),
                        'restored output, active state or decode work changed')
        return dict(result, replays=replays, attention_input=windows, selected_prefill_image='control')

    ctx.KEY, ctx.ROOT, ctx.ORDER = KEY, ROOT, ORDER
    local = bank.previous.read(speed.SPEED_ROOT / 'record.json')
    ctx.SCRIPTS = list(dict.fromkeys((*ctx.SCRIPTS, *local['sources'], THIS, stock.THIS, prior.THIS)))
    ctx.RUNTIME_FIELDS += ('compact_speed_sha256', 'stock_context_sha256', 'context_plan')
    ctx.command = lambda row, arm: base_command(row, arm.split('-')[0])
    ctx.runtime, ctx.environment, ctx.case_plan = runtime, environment, case_plan
    ctx.requests, ctx.exchange, ctx.inspect = requests, exchange, inspect
    return ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == stock.basis.reference.model.PYTHON and action in ('prepare', *ORDER),
            'use the pinned interpreter and one planned context stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        ctx = experiment()
        ctx.prepare() if action == 'prepare' else ctx.run(action)
