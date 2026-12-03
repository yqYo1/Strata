"""Check weak-workload oracles and the offer-based eligibility decision."""

from dataclasses import replace
import hashlib
import json
import unittest

import dflash2_weak_benchmark as weak
from dflash2_weak_workloads import contradiction_audit, revision_review, validate_answer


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
