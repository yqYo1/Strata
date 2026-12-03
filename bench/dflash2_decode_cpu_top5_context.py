"""Check the physical context and restored decode on the measured CPU top-five build."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_decode_cpu_top5_clocks as clocks
import dflash2_prefill_dual_aot_context as prior


bank, basis, require = prior.bank, prior.basis, prior.require
physical, aligned = prior.physical, prior.reference.aligned
speed, admission = clocks.speed, clocks.speed.admission
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_cpu_top5_context_v1'
ROOT = bank.B / KEY.replace('_', '-')
REPEAT_KEY = 'dflash2_decode_cpu_top5_context_v2'
REPEAT_ROOT = bank.B / REPEAT_KEY.replace('_', '-')
RESTORE_OUTPUTS = 16


def stock_reference():
    first = prior.failed_control()
    stop_key = prior.case_key('control')
    stop = basis.validation.committed(bank.RESULT, (stop_key,))
    require(prior.closed(stop, 'closed') and tuple(stop['outcomes']) == ('stop',)
            and prior.passed_case(stop['outcomes']['stop'], 'control')
            and stop['original_context_sha256'] == bank.signature(first)
            and stop['stop_send_after_rows'] == prior.STOP_SEND_ROWS,
            'require the committed replacement STOP control')
    initial, recovered = (bank.previous.read(bank.B / key.replace('_', '-') / 'record.json')
                          for key in (prior.FAILED_KEY, stop_key))
    require(physical.terminal.compact(initial) == first and physical.terminal.compact(recovered) == stop,
            'the sealed JIT context records changed')
    fields = ('binary', 'diagnostic', 'build_sha256', 'boot', 'driver', 'configuration', 'runtime_manifest',
              'environment_template', 'validated_dflash2_args', 'model_assets', 'native_validation_probe',
              'dflash2_assets', 'python_selected')
    require(all(recovered[k] == initial[k] for k in fields), 'the qualified JIT contexts differ in launch inputs')
    plans = {case['arm']: case for case in (*initial['plans'][:-1], *recovered['plans'])}
    outcomes = dict(first['outcomes'], **stop['outcomes'])
    require(tuple(plans) == tuple(outcomes) == physical.ORDER, 'incomplete original context cases')
    return initial, plans, outcomes, bank.signature([first, stop])


def experiment(repeat=False):
    ctx = physical.experiment()
    original, plans, outcomes, context_sha = stock_reference()
    short = physical.reset_prompt()
    base_requests, base_plan, base_exchange = ctx.requests, ctx.case_plan, ctx.exchange

    def runtime():
        proof = clocks.baseline(repeat=repeat)
        if repeat:
            native, identity, _ = admission.checked_weighted_native()
        else:
            native, identity = admission.checked_native()
        shared = ('boot', 'driver', 'runtime_manifest', 'native_validation_probe', 'model_assets',
                  'dflash2_assets', 'python_selected')
        require(native['binaries']['strata'] == proof['binary'] and native['native_source_commit'] == proof['native_source_commit']
                and identity == proof['native_build_sha256'] and native['base_binary'] == original['binary']
                and native['base_build_sha256'] == original['build_sha256']
                and all(proof[k] == original[k] for k in shared),
                'require the timed candidate projected onto the exact JIT context build')
        return native, dict(original, cpu_top5_speed_sha256=proof['cpu_top5_speed_sha256'],
                            stock_context_sha256=context_sha,
                            stop_send_after_rows=prior.STOP_SEND_ROWS, restore_output_limit=RESTORE_OUTPUTS), identity

    def environment(row, case):
        def jit_settings(root):
            return dict(physical.environment(row, dict(case, root=root)),
                        **{physical.KV_REUSE: '1', aligned.reader.INPUT: '1', prior.timing.PAIRED_ENV_SELECTOR: '0'})

        reference = plans[case['arm']]
        require(bank.signature(jit_settings(reference['root'])) == reference['environment_sha256'],
                'the pinned JIT context settings changed')
        env = jit_settings(case['root'])
        require(admission.FLAG not in env, 'unexpected inherited CPU cutoff')
        env[admission.FLAG] = '1'
        return env

    def requests(arm):
        for label, wire, expected in base_requests(arm):
            if label == 'restore-full':
                require(arm == 'parked' and wire.startswith(b'GEN 1 ') and expected[1] == 1,
                        'the original parked continuation changed')
                wire = f'GEN {RESTORE_OUTPUTS} '.encode() + wire[len(b'GEN 1 '):]
                expected = (expected[0], RESTORE_OUTPUTS, expected[2])
            yield label, wire, expected

    def case_plan(row, arm):
        case = base_plan(row, arm)
        reference = plans[arm]
        require(case['command'][1:] == reference['command'][1:], 'the context CLI settings changed')
        for base, new, sealed in zip(base_requests(arm), case['requests'], reference['requests'], strict=True):
            label, wire, expected = base
            require(sealed == dict(label=label, wire_bytes=len(wire), sha256=physical.restore.signature_bytes(wire),
                                   expected=list(expected) if isinstance(expected, tuple) else expected),
                    'the original context fixture changed')
            require(label == 'restore-full' or new == sealed, 'an unrelated context request changed')
        return dict(case, stop_send_after_rows=prior.STOP_SEND_ROWS) if arm == 'stop' else case

    def exchange(io, arm, frozen, vocab):
        if arm == 'stop':
            return physical.exchange(physical.terminal.exchange, io, arm, frozen, vocab, short,
                                     stop_at_rows=prior.STOP_SEND_ROWS)
        return base_exchange(io, arm, frozen, vocab)

    def inspect(log, arm, responses, previous, pid, probe):
        result = physical.inspect(log, arm, responses, previous, pid, probe)
        reference = outcomes[arm]
        windows = aligned.input_windows(log, aligned.SPANS[arm], borrow=True)
        require(windows == reference['attention_input'] and aligned.kv_work(result) == aligned.kv_work(reference),
                'the checked context placement or KV work changed')
        prior.timing.check_image(log, 'control', len(windows))
        expected = physical.parity_fields(reference)
        actual = physical.parity_fields(result)
        if arm in ('fresh', 'parked'):
            fill = actual['requests']['fill']
            require(fill == expected['requests']['fill'] and int(fill['state']['L']) == physical.CAPACITY
                    and fill['generated'] == 0, 'the final physical slot or anchor state changed')
        if arm == 'stop':
            require(actual['cancelled'] == expected['cancelled'], 'cancellation or checked drain changed')
        if arm == 'parked':
            restored = result['requests']['restore-full']
            require(all(restored[k] == expected['requests']['restore-full'][k]
                        for k in ('prompt', 'reused', 'publications', 'snapshot'))
                    and 1 < restored['generated'] <= RESTORE_OUTPUTS and restored['offered'] > 0,
                    'require the original restored image and a multi-token continuation')

        labels = (('cancel',) if arm == 'stop' else ()) + tuple(responses)
        omissions = dict(zip(labels, map(int, admission.OMITTED.findall(log)), strict=True))
        require(all((omissions[label] > 0) == (response['generated'] > 1) for label, response in responses.items())
                and omissions.get('cancel', 0) == 0, 'CPU cutoff did not respect the anchor or cancelled refill')
        return dict(result, omitted_entries=omissions, attention_input=windows, selected_prefill_image='control')

    ctx.KEY, ctx.ROOT = (REPEAT_KEY, REPEAT_ROOT) if repeat else (KEY, ROOT)
    speed_root = speed.REPEAT_ROOT if repeat else speed.ROOT
    comparison = bank.previous.read(speed_root / 'record.json')
    ctx.SCRIPTS = list(dict.fromkeys((*ctx.SCRIPTS, *comparison['sources'], THIS, clocks.THIS,
                                    clocks.timing.THIS, clocks.timing.EXPERT_LAYOUT)))
    ctx.RUNTIME_FIELDS += ('cpu_top5_speed_sha256', 'stock_context_sha256', 'stop_send_after_rows', 'restore_output_limit')
    ctx.runtime, ctx.environment, ctx.case_plan = runtime, environment, case_plan
    ctx.requests, ctx.exchange, ctx.inspect = requests, exchange, inspect
    return ctx


if __name__ == '__main__':
    repeat = sys.argv[1:2] == ['--repeat']
    if repeat:
        del sys.argv[1]
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', *physical.ORDER),
            'use the pinned interpreter and one planned context stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        ctx = experiment(repeat=repeat)
        ctx.prepare() if action == 'prepare' else ctx.run(action)
