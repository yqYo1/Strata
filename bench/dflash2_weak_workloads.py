"""Deterministic contradiction and code-review prompts for DFlash2 screening."""

import csv
import hashlib
import io
import json
import random

from dflash2_reconciliation_fixture import JSON_BLOCK, validate_answer


VERSION = 'weak-agreement-v1'
AUDIT_CASES = 160
REVIEW_CASES = 210
SITES = ('coast', 'harbor', 'inland')
VALUES = ('hold', 'release', 'reschedule', 'reinspect')
QUESTIONS = (7, 19, 47, 68, 94, 116, 135, 157)
SETTLEMENT_CASE = 'settlement-audit'
SETTLEMENT_ACCOUNTS = 128
SETTLEMENT_QUERIES = 72
SETTLEMENT_CUTOFF = 31


def ledger(fields, rows):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(fields)
    writer.writerows(rows)
    return out.getvalue()


def shuffled(rows):
    return sorted(rows, key=lambda row: hashlib.sha256(f'{VERSION}:{row[0]}'.encode()).digest())


def read_rows(text):
    return list(csv.DictReader(io.StringIO(text)))


def audit_result(text, tasks):
    """Apply report eligibility and precedence to the delivered records."""
    rows = read_rows(text)
    result = {}
    for case, site, day in tasks:
        records = [r for r in rows if r['case'] == case and r['site'] in (site, 'all')
                   and r['signed'] == 'yes' and int(r['issued']) <= day < int(r['expires'])]
        exceptions = [r for r in records if r['kind'] == 'exception' and r['site'] == site]
        rules = [r for r in records if r['kind'] == 'policy' and r['site'] == 'all']
        winner = max(exceptions or rules, key=lambda r: int(r['issued']))
        claim = max((r for r in records if r['kind'] == 'inspection' and r['site'] == site),
                    key=lambda r: int(r['issued']))
        result[case] = dict(rule=winner['id'], action=winner['action'], claim=claim['id'],
                            assessment='agrees' if claim['action'] == winner['action'] else 'contradicts')
    return result


def contradiction_audit():
    rows, tasks = [], []
    for i in range(AUDIT_CASES):
        case = f'docket-{i:03d}'
        site = SITES[(i * 13) % len(SITES)]
        other = SITES[(i * 13 + 1) % len(SITES)]
        day = 24 + (i * 11) % 9
        base = VALUES[i % len(VALUES)]
        alternate = VALUES[(i + 1) % len(VALUES)]
        third = VALUES[(i + 2) % len(VALUES)]
        for j, (kind, region, signed, issued, expires, action) in enumerate((
            ('policy', 'all', 'yes', day - 12, day + 9, third),
            ('policy', 'all', 'yes', day - 2, day + 7, base),
            ('exception', site, 'yes', day - 9, day if i % 5 in (0, 1) else day + 3, alternate),
            ('exception', other, 'yes', day - 1, day + 9, third),
            ('exception', site, 'no', day, day + 8, third),
            ('exception', site, 'yes', day + 1, day + 9, base),
            ('inspection', site, 'yes', day - 5, day + 5, third),
            ('inspection', site, 'yes', day - 1, day + 1, base if i % 4 == 0 else alternate),
            ('inspection', site, 'no', day, day + 6, third),
            ('inspection', other, 'yes', day, day + 6, base),
        )):
            rows.append((f'a{i:03d}-{j:02d}', case, kind, region, signed, issued, expires, action))
        if i in QUESTIONS:
            tasks.append((case, site, day))

    text = ledger(('id', 'case', 'kind', 'site', 'signed', 'issued', 'expires', 'action'), shuffled(rows))
    questions = '\n'.join(f'{case} at {site} on day {day}' for case, site, day in tasks)
    prompt = f"""Review the archive extracts for the operations handover.
Apply these rules as of the requested day for each docket. A record is active
when it is signed, its issued day is at or before the requested day, and the
requested day is strictly before expires. A site exception for the requested
site overrides a company policy, even when the company policy was issued later.
Use the latest issued active record within the winning category. Company policy
records apply to all sites. For the comparison claim use the latest active
inspection explicitly from the requested site. An inspection states an action
but has no authority to change it.

Requested dockets:
{questions}

BEGIN ARCHIVE
{text}END ARCHIVE

Write a visible handover of at least 512 characters explaining differences in
precedence and timing across these cases. Finish with one fenced json object.
Its keys must be exactly the requested docket IDs. Each object value has four
string fields: rule (controlling record ID), action, claim (inspection record
ID), and assessment ("agrees" or "contradicts"). Do not treat rows for other
dockets or unsigned statements as controlling evidence.
"""
    return dict(messages=[dict(role='user', content=prompt)], expected=audit_result(text, tasks))


def review_result(text, tasks):
    """Evaluate the stated revision, withdrawal and interval rules."""
    rows = read_rows(text)
    result = {}
    for case, left, right in tasks:
        records = [r for r in rows if r['case'] == case]
        newest = {}
        for row in records:
            key = row['item']
            if key not in newest or int(newest[key]['rev']) < int(row['rev']):
                newest[key] = row
        selected = sorted(r['id'] for r in newest.values() if r['status'] == 'live'
                          and max(left, int(r['start'])) < min(right, int(r['end'])))
        result[case] = selected
    return dict(patch='B', selected=result)


def revision_review():
    rows, tasks = [], []
    for i in range(REVIEW_CASES):
        case = f'window-{i:03d}'
        left, width = 64 + (i * 13) % 97, 9 + (i * 11) % 17
        right = left + width
        for j, (item, rev, status, start, end) in enumerate((
            ('fern', 1, 'live', left, right),
            ('fern', 5, 'withdrawn', right + 1, right + 3),
            ('slate', 3, 'live', left + 2, right - 1),
            ('slate', 8, 'live', right, right + 4),
            ('linen', 2, 'live', left - 3, left + 1),
            ('linen', 7, 'live', left + (i % 3) - 1, right + 2),
            ('ochre', 2, 'live', left - 4, left if i % 5 else left + 1),
            ('sage', 2, 'withdrawn', left - 1, right + 1),
            ('sage', 6, 'live', left - 3, left if i % 4 else right - 2),
        )):
            rows.append((f'b{i:03d}-{j:02d}', case, item, rev, status, start, end))
        if i in QUESTIONS:
            tasks.append((case, left, right))

    text = ledger(('id', 'case', 'item', 'rev', 'status', 'start', 'end'), shuffled(rows))
    questions = '\n'.join(f'{case} [{left}, {right})' for case, left, right in tasks)
    prompt = f"""Review a fix to a rendering schedule for immutable records. Each query
uses one case and a half-open interval. For each item within the case, only the
highest numeric revision exists for the query. If that revision is withdrawn or
does not intersect the query, older revisions cannot reappear. Return the
record IDs of live winning revisions with a non-empty intersection.

Current implementation (which incorrectly allows superseded revisions):
    def select_case(rows, lo, hi):
        kept = [r for r in rows if r.status == 'live' and r.start < hi and lo < r.end]
        return sorted(pick_newest_per_item(kept), key=lambda r: r.id)

Review these proposed changes:
A. Remove withdrawals before grouping. Then select the newest remaining version
   per item and apply the original intersection check.
B. Select the newest revision per item from the whole case. Then require a
   live revision and a non-empty half-open intersection before sorting by ID.
C. Select the newest revision per item from the whole case. Then require a
   live revision and use r.start <= hi and lo <= r.end before sorting by ID.

Requested cases:
{questions}

BEGIN RECORDS
{text}END RECORDS

Write at least 512 visible characters explaining the flaw, the minimal fix,
and counterexamples for both rejected alternatives. Finish with one fenced
json block containing exactly "patch" (the chosen letter) and "selected"
(an object whose keys are all requested case names and whose values are
sorted arrays of the selected record IDs).
"""
    return dict(messages=[dict(role='user', content=prompt)], expected=review_result(text, tasks))


def settlement_result(accounts_csv, events_csv, requested, cutoff):
    fees = {row['account']: int(row['fee_minor']) for row in read_rows(accounts_csv)}
    latest = {}
    for row in read_rows(events_csv):
        if int(row['posted']) > cutoff:
            continue
        slot = (row['account'], row['transaction'])
        previous = latest.get(slot)
        if previous is None or int(row['revision']) > int(previous['revision']):
            latest[slot] = row
        elif row['revision'] == previous['revision'] and row != previous:
            raise ValueError('conflicting deliveries of one settlement revision')
    answer = {account: dict(net_minor=0, effective=[]) for account in requested}
    for (account, _), row in latest.items():
        if account not in answer:
            continue
        answer[account]['effective'].append(row['id'])
        if row['state'] == 'settled':
            answer[account]['net_minor'] += int(row['units']) * int(row['unit_minor']) - fees[account]
    for value in answer.values():
        value['effective'].sort()
    return answer


def settlement_audit(seed=1):
    """Build a reproducible ledger whose visible answer needs many exact rows."""
    rng = random.Random(f'{SETTLEMENT_CASE}:{seed}')
    accounts, events = [], []
    for i in range(SETTLEMENT_ACCOUNTS):
        account = f'AC-{seed}-{i:03d}'
        accounts.append((account, rng.randint(1, 9)))
        for transaction in ('deposit', 'delivery'):
            posted = rng.randint(10, 20)
            for rev, day in enumerate((posted, posted + 2, rng.randint(26, 35), rng.randint(32, 39)), 1):
                event = (f'{seed}-{i:03d}-{transaction[0]}{rev}', account, transaction, rev, day,
                         'void' if rng.randrange(4) == 0 else 'settled', rng.randint(3, 42), rng.randint(7, 98))
                events.append(event)
                if rev == 2:
                    events.append(event)
    requested = sorted(rng.sample([account for account, _ in accounts], SETTLEMENT_QUERIES))
    accounts_csv = ledger(('account', 'fee_minor'), shuffled(accounts))
    events_csv = ledger(('id', 'account', 'transaction', 'revision', 'posted', 'state', 'units', 'unit_minor'),
                        shuffled(events))
    prompt = f"""Reconcile the settlement register as of posted day {SETTLEMENT_CUTOFF}.
Resolve each (account, transaction) independently. Ignore events posted after
that day, then keep the highest numeric revision of each transaction. Duplicate
deliveries are identical and count once. A winning void revision supersedes the
older revisions and contributes zero. A winning settled revision contributes
units times unit_minor, minus the account's fee_minor. All arithmetic is in
integer minor units. Sum those contributions for each requested account.

Requested accounts, one complete answer row per account:
{', '.join(requested)}

BEGIN ACCOUNT TABLE
{accounts_csv}END ACCOUNT TABLE

BEGIN EVENT TABLE
{events_csv}END EVENT TABLE

Write a visible audit explanation of at least 512 characters. Explain how
duplicates, voids and the cutoff affect the result. Finish with one fenced json
object whose keys are exactly the requested accounts. Each value has exactly
two fields: net_minor (the calculated integer), and effective (the sorted list
of winning event IDs, including winning void revisions).
"""
    return dict(messages=[dict(role='user', content=prompt)],
                expected=settlement_result(accounts_csv, events_csv, requested, SETTLEMENT_CUTOFF))


def validate_settlement_answer(text, expected):
    validate_answer(text, expected)
    actual = json.loads(JSON_BLOCK.search(text)[1])
    if any(type(row['net_minor']) is not int for row in actual.values()):
        raise ValueError('settlement amounts must be JSON integers')


CASES = {'contradiction-audit': contradiction_audit, 'revision-review': revision_review,
         SETTLEMENT_CASE: settlement_audit}
