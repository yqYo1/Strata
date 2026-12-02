"""Generate and score a long-context ledger task for the DFlash2 prefill sweep."""

import csv
import hashlib
import io
import json

from dflash2_reconciliation_fixture import JSON_BLOCK


UNITS = ('unit-juniper', 'unit-orchid', 'unit-quartz')
FIELDS = ('record', 'unit', 'sequence', 'status', 'code')
ROW_COUNT = 8600
RELEVANT = {
    602: ('entry-j1', UNITS[0], 14, 'accepted', 'sage-20'),
    614: ('entry-o3', UNITS[1], 93, 'rejected', 'linen-27'),
    638: ('entry-q2', UNITS[2], 46, 'accepted', 'amber-81'),
    4287: ('entry-q1', UNITS[2], 12, 'accepted', 'silver-51'),
    4300: ('entry-j3', UNITS[0], 84, 'rejected', 'violet-34'),
    4328: ('entry-o2', UNITS[1], 51, 'accepted', 'ivory-39'),
    7907: ('entry-o1', UNITS[1], 22, 'accepted', 'slate-19'),
    7920: ('entry-q3', UNITS[2], 72, 'rejected', 'copper-61'),
    7941: ('entry-j2', UNITS[0], 63, 'accepted', 'ochre-67'),
}


def expected_answer(ledger):
    """Resolve the question by scanning the delivered CSV."""
    answer = {}
    for row in csv.DictReader(io.StringIO(ledger)):
        unit = row['unit']
        if unit not in UNITS or row['status'] != 'accepted':
            continue
        sequence = int(row['sequence'])
        if unit in answer:
            if sequence == answer[unit]['sequence']:
                raise ValueError(f'duplicate accepted sequence for {unit}')
            if sequence < answer[unit]['sequence']:
                continue
        answer[unit] = dict(record=row['record'], sequence=sequence, code=row['code'])
    if set(answer) != set(UNITS):
        raise ValueError('the ledger has no accepted entry for a requested unit')
    return answer


def build():
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator='\n')
    writer.writerow(FIELDS)
    for index in range(ROW_COUNT):
        row = RELEVANT.get(index)
        if row is None:
            row = (
                f'entry-{index:05d}', f'unit-{index * 73 % 1999:04d}',
                10 + index * 47 % 997, 'rejected' if index % 7 == 3 else 'accepted',
                f'stock-{index * 91 % 9973:04d}',
            )
        writer.writerow(row)
    ledger = buffer.getvalue()
    request = f"""Audit the synthetic inventory ledger below for {', '.join(UNITS)}.
For each requested unit, select the accepted entry with the highest numeric sequence.
The rows are unordered. Reject every entry marked rejected, even if its sequence is higher.
Report the exact record, integer sequence and code of the selected entries. End with a
single fenced json block whose keys are the three requested unit names. Each value
must be an object with exactly the fields record, sequence and code.
You may briefly explain your findings before the JSON block.

BEGIN LEDGER
{ledger}END LEDGER

Apply the opening instructions to the three requested units and return your audit."""
    return dict(version='long-ledger-v1', records=ROW_COUNT,
                prompt_sha256=hashlib.sha256(request.encode()).hexdigest(),
                messages=[dict(role='user', content=request)], expected=expected_answer(ledger))


def validate_answer(text, expected):
    """Score the visible answer independently of its reasoning and generation length."""
    record = JSON_BLOCK.search(text)
    if record is None:
        raise ValueError('missing final fenced JSON answer')

    def unique_object(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError('duplicate JSON fields in the answer')
        return result

    actual = json.loads(record[1], object_pairs_hook=unique_object)
    if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError('the reported entries differ from the ledger')
