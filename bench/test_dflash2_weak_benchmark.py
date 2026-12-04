"""Check weak-workload oracles and the offer-based eligibility decision."""

from dataclasses import replace
import hashlib
import json
import unittest

import dflash2_weak_benchmark as weak
from dflash2_weak_workloads import (
    SETTLEMENT_QUERIES, contradiction_audit, revision_review, settlement_audit, settlement_result,
    validate_answer, validate_settlement_answer,
)


class WeakWorkloads(unittest.TestCase):
    def test_active_exception_and_expiry(self):
        expected = contradiction_audit()['expected']
        self.assertEqual(expected['docket-007'],
                         dict(rule='a007-02', action='hold', claim='a007-07', assessment='agrees'))
        self.assertEqual(expected['docket-135'],
                         dict(rule='a135-01', action='reinspect', claim='a135-07', assessment='contradicts'))

    def test_revision_precedes_withdrawal_and_interval_checks(self):
        expected = revision_review()['expected']
        self.assertEqual(expected['patch'], 'B')
        self.assertEqual(expected['selected']['window-007'], ['b007-05'])
        self.assertEqual(expected['selected']['window-116'], ['b116-05', 'b116-08'])
        answer = 'This revision supersedes conflicting rows in the half-open interval. ' * 9
        validate_answer(f'{answer}\n```json\n{json.dumps(expected)}\n```', expected)
        wrong = dict(expected, patch='C')
        with self.assertRaisesRegex(ValueError, 'differs'):
            validate_answer(f'{answer}\n```json\n{json.dumps(wrong)}\n```', expected)

    def test_request_hash_binds_sampler(self):
        client = weak.model.reconciliation
        parameters = weak.client.long_generation.sampling_request(
            weak.client.long_generation.sampling_plan('qwen-thinking', 2), 0)
        body = weak.client.chat_body(revision_review()['messages'], client.OUTPUT_CAP, True,
                                     request_overrides=parameters)
        h = hashlib.sha256(json.dumps(body).encode()).hexdigest()
        case = replace(client.RECONCILIATION, build=revision_review, wire_sha256=h,
                       request_parameters=tuple(parameters.items()))
        self.assertEqual(client.request_body(case)[1], body)
        with self.assertRaisesRegex(ValueError, 'wire body changed'):
            client.request_body(replace(case, request_parameters=()))

    def test_settlement_resolves_revision_before_charge(self):
        accounts = 'account,fee_minor\na,5\n'
        events = ('id,account,transaction,revision,posted,state,units,unit_minor\n'
                  'd3,a,delivery,3,32,settled,9,20\n'
                  'b2,a,deposit,2,31,void,9,15\n'
                  'd2,a,delivery,2,31,settled,8,20\n'
                  'b1,a,deposit,1,21,settled,6,20\n'
                  'd2,a,delivery,2,31,settled,8,20\n')
        expected = dict(a=dict(net_minor=155, effective=['b2', 'd2']))
        self.assertEqual(settlement_result(accounts, events, ['a'], 31), expected)

    def test_settlement_seeds_have_complete_distinct_answer_keys(self):
        cases = [settlement_audit(seed) for seed in weak.SEEDS]
        self.assertEqual(cases[0], settlement_audit(weak.SEEDS[0]))
        self.assertEqual(sum(len(c['expected']) for c in cases), SETTLEMENT_QUERIES * len(cases))
        self.assertEqual(len(set().union(*(c['expected'] for c in cases))), SETTLEMENT_QUERIES * len(cases))
        explanation = 'Each charge uses the winning revision and the fee in the account table. ' * 9
        expected = cases[0]['expected']
        validate_settlement_answer(f'{explanation}\n```json\n{json.dumps(expected)}\n```', expected)
        missing = dict(cases[0]['expected'])
        missing.pop(next(iter(missing)))
        with self.assertRaisesRegex(ValueError, 'differs'):
            validate_settlement_answer(f'{explanation}\n```json\n{json.dumps(missing)}\n```', expected)
        loose = {key: dict(value, net_minor=float(value['net_minor'])) for key, value in expected.items()}
        with self.assertRaisesRegex(ValueError, 'integers'):
            validate_settlement_answer(f'{explanation}\n```json\n{json.dumps(loose)}\n```', expected)

    def test_only_eligible_repeats_confirm_weak_agreement(self):
        def sample(accepted=120, offered=400, finish='stop', correct=True, native_long=True):
            return [dict(evidence=dict(observation=dict(native_generated=1400 if native_long else 700,
                        native_generation_long_enough=native_long, native_tg=11.5, answer_correct=correct,
                        eligibility=dict(speed_eligible=True)),
                        samples=[dict(finish_reason=finish, ttft_s=80.0,
                                      drafts_accepted=accepted, drafts_offered=offered)]))]

        one = weak.decision(sample(accepted=100, offered=256))
        self.assertTrue(one['weak'])
        self.assertFalse(one['confirmation']['confirmed'])
        two = weak.decision(sample(), [one])
        three = weak.decision(sample(), [one, two])
        self.assertTrue(three['confirmation']['confirmed'])
        self.assertAlmostEqual(three['confirmation']['accepted_over_offered'], 340 / 1056)
        above = weak.decision(sample(accepted=161, offered=400), [one, two])
        self.assertTrue(above['eligible'])
        self.assertFalse(above['confirmation']['confirmed'])
        for kwargs in (dict(offered=255), dict(finish='length'), dict(correct=False), dict(native_long=False)):
            with self.subTest(**kwargs):
                self.assertFalse(weak.decision(sample(**kwargs), [one, two])['confirmation']['confirmed'])
