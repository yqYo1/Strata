"""Audit request-local state publication in the frozen compact Q8 context trial."""

import fcntl
import hashlib
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_q8_value_context as trial


bank, basis, original, require = trial.bank, trial.basis, trial.original, trial.require
KEY = 'dflash2_prefill_q8_context_frames_v2'
SOURCE = Path(__file__).resolve().relative_to(bank.P).as_posix()
STATE = re.compile(r'^strata serve: STATE_HASH L=(\d+)\b.*$', re.M)
PROMPT = re.compile(r'^strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in ', re.M)
SNAPSHOT = 'strata serve: SNAPSHOT_VERIFY '
ORDER = original.ORDER
PLAN = ('A completed request has exactly one state publication within its own native request markers. '
        'The marker binds prompt length and file input mode; completed prompt summaries bind reuse and read counts. '
        'A cancelled pass has no state publication. The parked restore proof precedes its request marker '
        'and follows the preceding state.')


def frames(log, arm, outcome):
    requests = dict(outcome['requests'])
    if arm == 'stop':
        requests = dict(cancel=dict(prompt=original.CHECKPOINT + 1, reused=0), **requests)
    markers = list(original.taps.REQUEST.finditer(log))
    require(requests and [tuple(map(int, marker.groups())) for marker in markers] ==
            [(res['prompt'], 0) for res in requests.values()],
            'native request length or input mode differs from the frozen text requests')
    require(not STATE.search(log[:markers[0].start()]), 'state publication before first request')
    ends = [marker.start() for marker in markers[1:]] + [len(log)]
    previous_state_end = 0
    results = {}
    for (label, res), marker, end in zip(requests.items(), markers, ends, strict=True):
        frame = log[marker.end():end]
        states = list(STATE.finditer(frame))
        if label == 'cancel':
            require(not states and original.taps.AUDIT_PREFIX not in frame
                    and 'strata DFlash2: eager,' not in frame and SNAPSHOT not in log[:end],
                    'cancelled request published state or draft input')
            results[label] = dict(prompt=res['prompt'], reused=0, state_published=False)
            previous_state_end = end
            continue

        require(len(states) == 1 and states[0][1] == res['state']['L'],
                'expected one matching state publication for ' + label)
        state, = states
        summaries = list(PROMPT.finditer(frame))
        require(len(summaries) == 1 and summaries[0].start() > state.end()
                and tuple(map(int, summaries[0].groups())) ==
                (res['prompt'], res['reused'], res['prompt'] - res['reused']),
                'prompt summary differs from the completed protocol response for ' + label)
        preceding = log[previous_state_end:marker.start()]
        require(preceding.count(SNAPSHOT) == int(label == 'restore-full')
                and SNAPSHOT not in frame[:state.start()],
                'snapshot verification is outside the restored request boundary')
        if label == 'restore-full':
            require(res['snapshot']['result'] == 'PASS' and int(res['snapshot']['upto']) == original.CAPACITY
                    and res['reused'] == original.CHECKPOINT, 'restored state is missing the full-image proof')
        if label == 'fill':
            require(original.checked_loan(frame[:state.start()]) == res['generation'] and
                    int(state[1]) == original.CAPACITY, 'wrong loan generation or terminal state position')
        results[label] = dict(prompt=res['prompt'], reused=res['reused'], state_position=int(state[1]),
                              loan_generation=res['generation'])
        previous_state_end = marker.end() + state.end()
    require(SNAPSHOT not in log[previous_state_end:], 'snapshot proof after the last state publication')
    return results


def pins():
    source = bank.stage.source.pin(bank.P, (SOURCE,))
    require(source['count'] == 1 and SOURCE in source['source_sha256'], 'commit the frame audit source')
    return source


def comparison():
    ctx = trial.experiment()
    row = bank.previous.read(trial.ROOT / 'record.json')
    published = basis.validation.committed(bank.RESULT, (trial.KEY,))
    require(ctx.compact(row) == published and row['ownership_closed'] and not row['active'],
            'require the exact committed context stage and closed native owners')
    return ctx, row


def audit(row, arm):
    case = row['plans'][ORDER.index(arm)]
    outcome = row['outcomes'][arm]
    require(outcome['passed'] and outcome['complete'] and outcome['ownership_closed']
            and outcome['native_exit_code'] == 0 and not outcome['fresh_faults'],
            'the original context outcome did not pass')
    root = Path(case['root'])
    entry, = json.loads((root / 'execution.json').read_text())
    owner = original.restore.owner_module
    require(root == trial.ROOT / arm and owner.closed(entry) and entry['exit_code'] == 0
            and entry['label'] == arm and entry['argv'] == case['command']
            and entry['pid'] == outcome['validation']['pid'],
            'owner receipt differs from the frozen context input or outcome')
    name = arm + '.stderr'
    log = (root / 'owned' / name).read_bytes()
    log_sha = hashlib.sha256(log).hexdigest()
    require(entry['logs'][name] == dict(bytes=len(log), sha256=log_sha),
            'diagnostic log changed after the original run')
    return dict(arm=arm, original_outcome_sha256=bank.signature(outcome), native_log_sha256=log_sha,
                request_frames=frames(log.decode(), arm, outcome))


def execute(action, arm):
    ctx, row = comparison()
    results = bank.previous.read(bank.RESULT)
    published = basis.validation.committed(bank.RESULT)
    current = pins()
    receipt = published.get(KEY)
    if receipt is None:
        require(action == 'audit' and arm == 'ordinary', 'start with the closed ordinary control')
        receipt = dict(plan=PLAN, source_commit=current['revision'], source_sha256=current['aggregate_sha256'],
                       context_source=row['source_commit'], build_sha256=row['build_sha256'], stages=[])
    require(receipt['plan'] == PLAN and receipt['source_sha256'] == current['aggregate_sha256']
            and dict(bank.stage.source.blobs(bank.P, receipt['source_commit'], (SOURCE,)))
                == {SOURCE: (bank.P / SOURCE).read_bytes()}
            and receipt['context_source'] == row['source_commit'] and receipt['build_sha256'] == row['build_sha256']
            and [stage['arm'] for stage in receipt['stages']] == list(ORDER[:ORDER.index(arm)])
            and all(stage['original_outcome_sha256'] == bank.signature(row['outcomes'][stage['arm']])
                    for stage in receipt['stages']), 'commit the previous frame audit on the same build')
    if action == 'run':
        require(arm != 'ordinary' and arm not in row['outcomes'], 'run the next planned diagnostic only')
        ctx.run(arm)
    else:
        stage = audit(row, arm)
        updated = dict(receipt, stages=[*receipt['stages'], stage])
        results[KEY] = updated
        bank.stage.write(bank.RESULT, results)
        print(json.dumps(stage), flush=True)


if __name__ == '__main__':
    action, arm = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('audit', 'run') and arm in ORDER,
            'use the pinned interpreter and select one planned frame audit or context run')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        execute(action, arm)
