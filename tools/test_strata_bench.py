"""HTTP/usage and eligibility regression checks; no model or GPU is needed."""
import io
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import long_generation_bench as lg
import strata_bench as bench


def response(offered=1600, accepted=1200, generated=1152):
    return {"first": .1, "total": 2, "text": "print(1)\n"*100, "reasoning_text": "reasoning",
            "pieces": 2, "finish_reason": "length", "done_received": True,
            "request_sha256": "fixture", "err": None,
            "usage": {"prompt_tokens": 33000, "completion_tokens": generated,
                      "prompt_tokens_details": {"cached_tokens": 0}},
            "timings": {"prompt_n": 33000, "prompt_ms": 1000, "prompt_per_second": 33000,
                        "predicted_ms": 1000, "predicted_per_second": generated,
                        "draft_n": offered, "draft_n_accepted": accepted}}


class BenchmarkTest(unittest.TestCase):
    def test_sampling_profile_is_explicit_scoped_and_seed_is_bounded_before_launch(self):
        args = bench.parse_arguments(['--long-generation-only', '--long-generation-sampling',
            'qwen-thinking', '--long-generation-seed', '11'])
        self.assertEqual(args.long_generation_sampling, 'qwen-thinking')
        self.assertEqual(args.long_generation_seed, 11)
        for argv in (['--long-generation-sampling', 'qwen-thinking'],
                ['--long-generation-only', '--long-generation-seed', '1'],
                ['--long-generation-only', '--long-generation-sampling', 'qwen-thinking', '--long-generation-seed', '0'],
                ['--long-generation-only', '--long-generation-sampling', 'qwen-thinking', '--long-generation-seed', '-1'],
                ['--long-generation-only', '--long-generation-sampling', 'qwen-thinking',
                 '--long-generation-seed', str((1 << 63) - 1), '--runs', '2']):
            with self.subTest(argv=argv), patch('sys.stderr', io.StringIO()), self.assertRaises(SystemExit):
                bench.parse_arguments(argv)
        for seed in (True, 0, -1, 1.5, 1 << 63):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                lg.sampling_plan('qwen-thinking', seed)
        with self.assertRaises(ValueError):
            bench.Suite('', '', 131072, 1, True, generation_sampling='qwen-thinking')

    def test_default_greedy_wire_is_unchanged(self):
        messages = [{'role': 'user', 'content': 'wire control'}]
        overrides = {'chat_template_kwargs': {'enable_thinking': True}, 'reasoning_budget_tokens': 0}
        actual = bench.chat_body(messages, 16384, True,
            request_overrides={**overrides, **lg.sampling_request(lg.sampling_plan(), 0)})
        expected = {'model': 'strata', 'stream': True, 'max_tokens': 16384, 'temperature': 0,
            'messages': messages, 'chat_template_kwargs': {'enable_thinking': True},
            'reasoning_budget_tokens': 0, 'reasoning_effort': 'xhigh'}
        self.assertEqual(json.dumps(actual).encode(), json.dumps(expected).encode())

    def test_sampling_parameters_wire_journal_and_partial_identity_agree(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = bench.RequestJournal(Path(tmp), lambda text: text)
            suite = bench.Suite('http://localhost', '', 131072, 2, True, log=lambda _: None,
                want_long_generation=True, long_generation_only=True, workload_id='sampling-wire',
                generation_sampling='qwen-thinking', generation_seed=11, journal=journal)
            bodies = []
            def chat(_base, _key, messages, cap, think, **kwargs):
                body = bench.chat_body(messages, cap, think, request_overrides=kwargs.get('request_overrides'))
                bodies.append(body)
                raw = response()
                raw['request_sha256'] = hashlib.sha256(json.dumps(body).encode()).hexdigest()
                return raw
            with patch.object(bench, 'chat', side_effect=chat):
                suite.request('warm-up/chat', None, None, [], 24, True)
                suite.run_long_generation()
            self.assertEqual(bodies[0]['temperature'], 0)
            self.assertNotIn('seed', bodies[0])
            self.assertEqual([b['seed'] for b in bodies[1:]], [11, 11, 12, 12])
            for body in bodies[1:]:
                for key, value in dict(temperature=1.0, top_p=.95, top_k=20, min_p=0.0,
                        repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0,
                        penalty_last_n=0, max_tokens=16384, reasoning_budget_tokens=0,
                        reasoning_effort='xhigh').items():
                    self.assertEqual(body[key], value)
                self.assertIs(body['chat_template_kwargs']['enable_thinking'], True)
            events = [json.loads(line) for line in (Path(tmp)/'requests.jsonl').read_text().splitlines()]
            self.assertEqual(len(events), 2 * len(bodies))
            for body, start, end in zip(bodies, events[::2], events[1::2]):
                sha = hashlib.sha256(json.dumps(body).encode()).hexdigest()
                self.assertEqual(start['request_sha256'], sha)
                self.assertEqual(end['sample']['request_sha256'], sha)
            result = suite.out['long_generation']
            self.assertEqual(result['sampling'], suite.generation_sampling_metadata()['long_generation_sampling'])
            self.assertEqual(result['temperature'], 1.0)
            self.assertTrue(result['complete'])
            plan = lg.sampling_plan('qwen-thinking', 11)
            first = lg.sampling_request(plan, 0); first['seed'] = 99
            self.assertEqual(lg.sampling_request(plan, 0)['seed'], 11)
            failed = bench.Suite('http://localhost', '', 131072, 1, True, log=lambda _: None,
                want_long_generation=True, long_generation_only=True,
                generation_sampling='qwen-thinking', generation_seed=11)
            with patch.object(bench, 'chat', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                failed.run_long_generation()
            self.assertFalse(failed.out['long_generation']['complete'])
            self.assertEqual(failed.out['long_generation']['sampling'], plan)

    def test_sampling_profile_or_seed_difference_blocks_a_speed_comparison(self):
        metric = {'median': 10, 'min': 10, 'max': 10, 'n': 3}
        result = {'machine': {}, 'complete': True, 'comparison_identity': {
            'workload': {'nonce': 'sampling-control', 'nonce_policy': 'fixed-id'},
            'long_generation_sampling': lg.sampling_plan('qwen-thinking', 11)}, 'results': {
            'long_generation': {'workloads': {'regular-code': {'decode_tps': metric, 'eligible_runs': 3}}}}}
        for plan in (lg.sampling_plan(), lg.sampling_plan('qwen-thinking', 12)):
            other = json.loads(json.dumps(result)); other['comparison_identity']['long_generation_sampling'] = plan
            comparison = bench.compare_table(result, other)
            self.assertIn('not comparable', comparison); self.assertNotIn('+0.0%', comparison)

    def test_short_exact_cli_requires_explicit_diagnostic_scope(self):
        for n in (1286, 4956, 8193, 19665, 24577):
            args = bench.parse_arguments(['--prefill-exact-tokens', str(n),
                '--prefill-short-diagnostic', '--profile-request-gates', '--runs', '4'])
            self.assertEqual(args.prefill_exact_tokens, n)
            self.assertTrue(args.prefill_only and args.think and args.prefill_short_diagnostic)
        for argv in (['--prefill-exact-tokens', '1286'],
                ['--prefill-exact-tokens', '1023', '--prefill-short-diagnostic'],
                ['--prefill-short-diagnostic'],
                ['--prefill-only', '--prefill-tokens', '1286'],
                ['--prefill-exact-tokens', '32768', '--prefill-short-diagnostic'],
                ['--prefill-exact-tokens', '1286', '--prefill-short-diagnostic', '--long']):
            with self.subTest(argv=argv), patch('sys.stderr', io.StringIO()), self.assertRaises(SystemExit):
                bench.parse_arguments(argv)

    def test_short_exact_result_does_not_qualify_long_input(self):
        suite = bench.Suite('http://localhost', '', 131072, 2, True, log=lambda _: None,
            prefill_only=True, prefill_exact_tokens=1286, short_prefill_diagnostic=True)
        self.assertEqual(suite.prefill_plan()['scope'], 'short-input-diagnostic')
        raw = response(generated=24)
        raw['usage']['prompt_tokens'] = raw['timings']['prompt_n'] = 1286
        result = bench.prefill_eligibility(raw, {'ok': True}, 1286, 131072)
        self.assertTrue(result['eligible'])
        self.assertFalse(result['long_input_extent'])
        with self.assertRaises(ValueError):
            bench.Suite('http://localhost', '', 131072, 2, True,
                prefill_only=True, prefill_exact_tokens=1286)

    def exact_suite(self, target=32768, runs=2, *, standard_warmup=False):
        return bench.Suite('http://localhost','',65536,runs,True,log=lambda _:None,
            prefill_only=True,prefill_exact_tokens=target,workload_id='exact-fixture',
            standard_warmup=standard_warmup)

    @staticmethod
    def counted_chars(messages, timeout):
        return len(messages[0]['content'])+29

    def count_endpoint(self, base, key, messages, timeout):
        return self.counted_chars(messages,timeout)

    def exact_reply(self, suite, mutate=None):
        def reply(_base,_key,messages,cap,think):
            raw=response(generated=24)
            if messages[0]['content'].startswith('[bench '):
                self.assertEqual(len(suite.frozen_prefill_hashes),suite.runs)
                self.assertTrue(think)
                actual=self.counted_chars(messages,30)
                raw['usage']['prompt_tokens']=raw['timings']['prompt_n']=actual
                raw['timings']['prompt_per_second']=actual
                raw['request_sha256']=hashlib.sha256(json.dumps(bench.chat_body(messages,cap,think)).encode()).hexdigest()
                if mutate:
                    mutate(raw)
            return raw
        return reply

    def test_exact_prefill_corpus_preserves_count_and_comparison_identity(self):
        corpus = "A sample from the exact prefill corpus.\n" * 1000
        suite = bench.Suite("http://localhost", "", 65536, 2, True, log=lambda _: None,
            prefill_only=True, prefill_exact_tokens=32768, workload_id="corpus", prefill_corpus=corpus)
        digest = hashlib.sha256(corpus.encode("utf-8")).hexdigest()
        self.assertEqual(suite.prefill_plan()["corpus_sha256"], digest)
        self.assertNotIn("corpus_sha256", self.exact_suite().prefill_plan())
        with patch.object(bench, "count_chat_tokens", side_effect=self.count_endpoint), \
             patch.object(bench, "chat", side_effect=self.exact_reply(suite)) as chat:
            suite.run_prefill_only()
        first, second = (call.args[2][0]["content"] for call in chat.call_args_list[1:])
        self.assertIn(corpus[:200], first)
        self.assertNotEqual(first, second)
        self.assertEqual(len(set(suite.frozen_prefill_hashes.values())), 2)
        self.assertTrue(suite.out["prefill_only"]["complete"])

    def test_exact_prefill_cycles_multiple_corpora_and_records_the_actual_sequence(self):
        corpora = ["Distinct C++ benchmark material.\n" * 1500, "Distinct technical prose material.\n" * 1500]
        suite = bench.Suite("http://localhost", "", 65536, 4, True, log=lambda _: None,
            prefill_only=True, prefill_exact_tokens=32768, workload_id="corpus-cycle", prefill_corpus=corpora)
        digests = [hashlib.sha256(value.encode("utf-8")).hexdigest() for value in corpora]
        self.assertEqual(suite.prefill_plan()["corpus_sha256_cycle"], digests)
        self.assertNotIn("corpus_sha256", suite.prefill_plan())
        with patch.object(bench, "count_chat_tokens", side_effect=self.count_endpoint), \
             patch.object(bench, "chat", side_effect=self.exact_reply(suite)) as chat:
            suite.run_prefill_only()
        result = suite.out["prefill_only"]
        self.assertTrue(result["complete"])
        timed = [call.args[2][0]["content"] for call in chat.call_args_list[1:]]
        self.assertEqual(len(timed), 4)
        for content, expected in zip(timed, corpora * 2, strict=True):
            self.assertIn(expected[:100], content)
        self.assertEqual([s["corpus_sha256"] for s in result["requests"]], digests * 2)
        self.assertEqual([p["corpus_sha256"] for p in result["count_preflight"]], digests * 2)
        self.assertEqual(len(set(suite.frozen_prefill_hashes.values())), 4)
        parsed = bench.parse_arguments(["--prefill-exact-tokens", "32768", "--prefill-corpus", "a.txt",
                                        "--prefill-corpus", "b.txt", "--runs", "4"])
        self.assertEqual([path.name for path in parsed.prefill_corpus], ["a.txt", "b.txt"])

    def test_exact_prefill_freezes_all_bodies_before_any_timed_request(self):
        suite=self.exact_suite()
        with patch.object(bench,'count_chat_tokens',side_effect=self.count_endpoint) as counter, \
             patch.object(bench,'chat',side_effect=self.exact_reply(suite)) as chat:
            suite.run_prefill_only()
        result=suite.out['prefill_only']
        self.assertTrue(result['complete'])
        self.assertEqual(chat.call_count,3)  # One reported warmup, two timed requests.
        self.assertEqual(len(result['count_preflight']),2)
        self.assertLessEqual(counter.call_count,64)
        for row in result['requests']:
            self.assertEqual(row['actual_read_tokens'],32768)
            self.assertEqual(row['timing_frontend_state'],'post-count-preflight')
        for proof in result['count_preflight']:
            self.assertEqual(proof['counted_input_tokens'],32768)

    def test_standard_warmup_preserves_exact_prefill_bodies(self):
        args = bench.parse_arguments(['--prefill-exact-tokens', '32768', '--standard-warmup'])
        self.assertTrue(args.standard_warmup)
        hashes = []
        for standard in (False, True):
            suite = self.exact_suite(standard_warmup=standard)
            exact_reply = self.exact_reply(suite)

            def reply(*args):
                cap = args[3]
                return exact_reply(*args) if cap == bench.LONG_MAX_TOKENS else response(generated=cap)

            with patch.object(bench, 'count_chat_tokens', side_effect=self.count_endpoint), \
                    patch.object(bench, 'chat', side_effect=reply), \
                    patch.object(suite, 'request', wraps=suite.request) as request:
                suite.run()
            plan = suite.out['prefill_only']
            self.assertTrue(plan['complete'])
            expected = ['warm-up/chat']
            if standard:
                expected += ['calibration', 'calibration', 'warm-up/prompt']
            self.assertEqual([call.args[0] for call in request.call_args_list],
                             expected + ['prefill-only'] * 2)
            self.assertEqual(plan.get('warmup'), 'standard' if standard else None)
            hashes.append(suite.frozen_prefill_hashes)
        self.assertEqual(*hashes)

    def test_repeated_exact_prefill_requires_the_same_body_and_zero_kv_reuse(self):
        args = bench.parse_arguments(['--prefill-exact-tokens', '32768', '--prefill-repeat-body', '--runs', '2'])
        self.assertTrue(args.prefill_repeat_body)
        for reuse in (0, 1):
            with self.subTest(reuse=reuse):
                suite = bench.Suite('http://localhost', '', 65536, 2, True, log=lambda _: None,
                    prefill_only=True, prefill_exact_tokens=32768, workload_id='same-body',
                    prefill_repeat_body=True)
                reply = self.exact_reply(suite)
                replies = iter((0, 0, reuse))

                def respond(*args):
                    raw = reply(*args)
                    raw['usage']['prompt_tokens_details']['cached_tokens'] = next(replies)
                    return raw

                with patch.object(bench, 'count_chat_tokens', side_effect=self.count_endpoint), \
                     patch.object(bench, 'chat', side_effect=respond) as chat:
                    if reuse:
                        with self.assertRaises(bench.EngineRequestError):
                            suite.run_prefill_only()
                    else:
                        suite.run_prefill_only()
                cohort = suite.out['prefill_only']
                first, second = [call.args[2] for call in chat.call_args_list[1:]]
                self.assertEqual(first, second)
                self.assertEqual(len(set(suite.frozen_prefill_hashes.values())), 1)
                self.assertEqual([proof['run'] for proof in cohort['count_preflight']], [0, 1])
                self.assertEqual(cohort['requests'][1]['actual_reused_tokens'], reuse)
                self.assertEqual(cohort['complete'], reuse == 0)

    def test_exact_prefill_rejects_a_larger_count_that_meets_the_minimum(self):
        suite=self.exact_suite()
        def changed(raw):
            raw['usage']['prompt_tokens']+=1
            raw['timings']['prompt_n']+=1
        with patch.object(bench,'count_chat_tokens',side_effect=self.count_endpoint), \
             patch.object(bench,'chat',side_effect=self.exact_reply(suite,changed)) as chat:
            with self.assertRaisesRegex(bench.EngineRequestError,'actual prompt/read count differs'):
                suite.run_prefill_only()
        self.assertEqual(chat.call_count,2)
        self.assertFalse(suite.out['prefill_only']['complete'])

    def test_exact_prefill_rejects_changed_body_after_counting(self):
        suite=self.exact_suite()
        with patch.object(bench,'count_chat_tokens',side_effect=self.count_endpoint), \
             patch.object(bench,'chat',side_effect=self.exact_reply(suite,lambda raw:raw.update(request_sha256='changed'))):
            with self.assertRaisesRegex(bench.EngineRequestError,'timed body differs'):
                suite.run_prefill_only()

    def test_unreachable_count_is_bounded_and_does_not_calibrate_with_inference(self):
        suite=self.exact_suite(target=32769)
        with patch.object(bench,'count_chat_tokens',side_effect=lambda base,key,messages,timeout:2*len(messages[0]['content'])+100) as count, \
             patch.object(bench,'chat',return_value=response(generated=24)) as chat:
            with self.assertRaisesRegex(bench.EngineRequestError,'cannot construct the exact count'):
                suite.run_prefill_only()
        self.assertEqual(chat.call_count,1)
        self.assertLessEqual(count.call_count,32)

    def test_exact_prefill_rejects_conflicting_cli_scopes_before_launch(self):
        for tail in [['--prefill-tokens','65536'],['--prefill-scaling']]:
            with patch('sys.stderr',io.StringIO()),self.assertRaises(SystemExit) as stopped:
                bench.main(['--prefill-exact-tokens','32768',*tail])
            self.assertEqual(stopped.exception.code,2)

    def test_near_capacity_exact_prefill_keeps_count_and_context_headroom(self):
        args = bench.parse_arguments(['--prefill-exact-tokens', '253919', '--runs', '1'])
        options = dict(prefill_only=args.prefill_only, prefill_tokens=args.prefill_tokens,
                       prefill_exact_tokens=args.prefill_exact_tokens, log=lambda _: None)
        required = 253919 + 24 + 256
        too_small = bench.Suite('http://localhost', '', required - 1, 1, False, **options)
        with patch.object(bench, 'chat') as chat, patch.object(bench, 'count_chat_tokens') as count:
            with self.assertRaisesRegex(bench.EngineRequestError, f'known context >= {required}'):
                too_small.run_prefill_only()
            chat.assert_not_called()
            count.assert_not_called()

        suite = bench.Suite('http://localhost', '', 262144, 1, False, **options)
        with patch.object(bench, 'count_chat_tokens', side_effect=self.count_endpoint) as count, \
             patch.object(bench, 'chat', side_effect=self.exact_reply(suite)) as chat:
            suite.run_prefill_only()
        result = suite.out['prefill_only']
        self.assertTrue(result['complete'])
        self.assertEqual(result['requests'][0]['actual_read_tokens'], 253919)
        self.assertEqual(result['count_preflight'][0]['counted_input_tokens'], 253919)
        self.assertLessEqual(count.call_count, 32)
        self.assertEqual(chat.call_count, 2)

    def test_exact_and_minimum_prefill_limits_remain_distinct(self):
        self.assertEqual(bench.parse_arguments(['--prefill-exact-tokens', '261864']).prefill_exact_tokens, 261864)
        for arguments in (['--prefill-exact-tokens', '261865'],
                          ['--prefill-only', '--prefill-tokens', '131073']):
            with patch('sys.stderr', io.StringIO()), self.assertRaises(SystemExit) as stopped:
                bench.parse_arguments(arguments)
            self.assertEqual(stopped.exception.code, 2)

    def test_ttft_stops_at_reasoning_and_ignores_empty_stream_events(self):
        events = [dict(choices=[dict(delta=dict(role='assistant'))]),
                  dict(choices=[dict(delta={})]),
                  dict(choices=[dict(delta=dict(reasoning_content='first thought'))]),
                  dict(choices=[dict(delta=dict(content='later answer'))]),
                  dict(choices=[dict(delta={}, finish_reason='stop')],
                       usage=response()['usage'], timings=response()['timings'])]
        wire = b': keepalive\n\n' + b''.join(
            b'data: '+json.dumps(e).encode()+b'\n\n' for e in events) + b'data: [DONE]\n\n'
        with patch.object(bench.urllib.request, 'urlopen', return_value=io.BytesIO(wire)), \
             patch.object(bench.time, 'perf_counter', side_effect=[100, 100.25, 102]), \
             patch.object(bench.time, 'monotonic_ns', side_effect=[10, 20, 30]):
            raw = bench.chat('http://localhost', '', [], 24, True)
        self.assertEqual(raw['first'], .25)
        self.assertEqual(raw['total'], 2)
        self.assertEqual(raw['reasoning_text'], 'first thought')

    def test_scaling_preserves_actual_counts_first_use_and_warmed_order(self):
        suite = bench.Suite('http://localhost', '', 131072, 3, False, log=lambda _: None,
                            prefill_only=True, characterize_prefill=True)
        seen = []
        def prompt(tokens, run, fixed=False):
            self.assertTrue(fixed)
            return [dict(role='user', content=f'{tokens}:{run}')]
        def reply(_url, _key, messages, cap, think):
            self.assertEqual(cap, 24)
            self.assertTrue(think)
            raw = response(generated=24)
            text = messages[-1]['content']
            if ':' not in text:
                return raw
            tokens, run = map(int, text.split(':'))
            actual = tokens+17
            seen.append((tokens, run))
            raw['usage']['prompt_tokens'] = raw['timings']['prompt_n'] = actual
            raw['timings']['prompt_ms'] = 2000+2*actual
            raw['timings']['prompt_per_second'] = actual/(raw['timings']['prompt_ms']/1000)
            return raw
        with patch.object(suite, 'prompt_for', side_effect=prompt), \
             patch.object(bench, 'chat', side_effect=reply):
            suite.run()
        result = suite.out['prefill_scaling']
        self.assertTrue(result['complete'])
        self.assertEqual(len(result['requests']), 18)
        self.assertEqual(result['first_long_request']['run'], -1)
        self.assertEqual(seen[0], (98304*5//4, -1))
        expected = [(n*5//4, r) for r in range(3) for n in bench.prefill_scaling.order(r)]
        self.assertEqual(seen[1:], expected)
        self.assertEqual(result['requests'][0]['actual_read_tokens'], 1297)
        self.assertAlmostEqual(result['linear_fit']['intercept_ms'], 2000)
        self.assertAlmostEqual(result['linear_fit']['ms_per_token'], 2)
        self.assertLess(result['approximation_models']['candidates']['affine']['max_held_out_relative_error'], 1e-9)
        self.assertIsNone(result['approximation_models']['selected_model'])
        self.assertNotIn('requests', suite.out['prompts']['1024-minimum'])
        rendered = bench.render_readme(dict(machine={}, results=suite.out,
            params=dict(mode='prefill-scaling'), complete=True))
        self.assertIn('TTFT s', rendered)
        self.assertIn('a+b*x+c*x^2', rendered)
        self.assertIn('Mean held-out error', rendered)

    def test_scaling_refuses_short_context_and_stops_on_reused_prefix(self):
        short = bench.Suite('', '', 123159, 1, True, prefill_only=True, characterize_prefill=True)
        with patch.object(bench, 'chat') as chat:
            with self.assertRaises(bench.EngineRequestError):
                short.run()
            chat.assert_not_called()
        suite = bench.Suite('', '', 131072, 1, True, prefill_only=True,
                            characterize_prefill=True, log=lambda _: None)
        def reply(*args):
            raw = response(generated=24)
            if len(calls) == 1:
                raw['usage']['prompt_tokens'] = raw['timings']['prompt_n'] = 120000
            if len(calls) == 2:
                raw['usage']['prompt_tokens_details']['cached_tokens'] = 1
            calls.append(1)
            return raw
        calls = []
        with patch.object(bench, 'chat', side_effect=reply):
            with self.assertRaises(bench.EngineRequestError):
                suite.run()
        self.assertEqual(len(calls), 3)
        result = suite.out['prefill_scaling']
        self.assertFalse(result['complete'])
        self.assertIsNone(result['linear_fit'])
        self.assertFalse(result['requests'][0]['eligible'])

    def test_bad_prefill_clock_stops_scaling_before_the_next_request(self):
        for invalid in (float('inf'),float('-inf'),float('nan'),None,True,0,-1,'1'):
            with self.subTest(prompt_ms=invalid):
                suite=bench.Suite('', '',131072,3,True,prefill_only=True,
                    characterize_prefill=True,log=lambda _:None)
                warmup=response(generated=24)
                bad=response(generated=24)
                bad['usage']['prompt_tokens']=bad['timings']['prompt_n']=120000
                bad['timings']['prompt_ms']=invalid
                with patch.object(bench,'chat',side_effect=[warmup,bad]) as chat:
                    with self.assertRaisesRegex(bench.EngineRequestError,'prompt_ms'):
                        suite.run()
                self.assertEqual(chat.call_count,2)
                cohort=suite.out['prefill_scaling']
                self.assertFalse(cohort['first_long_request']['eligible'])
                self.assertEqual(cohort['requests'],[])
                self.assertFalse(cohort['complete'])

    def test_approximation_checks_held_out_lengths_and_exposes_curvature(self):
        samples = [dict(actual_read_tokens=n, prompt_ms=1000+.2*n+1e-6*n*n)
                   for n in (1024, 4096, 16384, 32768, 65536, 98304)]
        models = bench.prefill_scaling.approximation_models(samples)['candidates']
        self.assertGreater(models['affine']['max_held_out_relative_error'], .1)
        self.assertLess(models['quadratic']['max_held_out_relative_error'], 1e-9)

    def test_larger_output_budget_is_explicit_and_keeps_body_and_context_gates(self):
        raw=response(generated=20000)
        self.assertFalse(lg.sample_eligibility(raw,bench.digest(raw))['eligible'])
        self.assertTrue(lg.sample_eligibility(raw,bench.digest(raw),maximum=32768,context=131072)['eligible'])
        for changed in ({'text':''},{'reasoning_text':''},{'done_received':False},
                        {'usage':dict(raw['usage'],completion_tokens=32769)}):
            bad=dict(raw,**changed)
            self.assertFalse(lg.sample_eligibility(bad,bench.digest(bad),maximum=32768,context=131072)['eligible'])
        for context in (65767,True,'131072'):
            self.assertFalse(lg.sample_eligibility(raw,bench.digest(raw),maximum=32768,context=context)['eligible'])
        for cap in (True,8192,16385):
            with self.assertRaises(ValueError):lg.sample_eligibility(raw,bench.digest(raw),maximum=cap)

    def test_budget_journal_and_suite_bind_the_same_thinking_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal=bench.RequestJournal(Path(tmp),lambda text:text)
            suite=bench.Suite('http://localhost','',131072,1,True,log=lambda _:None,
                want_long_generation=True,long_generation_only=True,generation_max_tokens=32768,
                workload_id='budget-control',journal=journal)
            def chat(_base,_key,messages,cap,think,**kwargs):
                self.assertEqual(cap,32768);self.assertIs(think,True)
                self.assertEqual(kwargs['request_overrides']['reasoning_budget_tokens'],0)
                raw=response(generated=20000)
                payload=json.dumps(bench.chat_body(messages,cap,think,kwargs.get('tools'),
                    kwargs.get('request_overrides'))).encode()
                raw['request_sha256']=hashlib.sha256(payload).hexdigest()
                return raw
            with patch.object(bench,'chat',side_effect=chat):suite.run_long_generation()
            self.assertEqual(suite.out['long_generation']['max_tokens'],32768)
            events=[json.loads(line)for line in (Path(tmp)/'requests.jsonl').read_text().splitlines()]
            for i,name in enumerate(lg.WORKLOADS):
                start,end=events[2*i:2*i+2]
                self.assertEqual(start['max_tokens'],32768);self.assertIs(start['thinking'],True)
                self.assertEqual(start['request_sha256'],end['sample']['request_sha256'])
                row=suite.out['long_generation']['workloads'][name]['requests'][0]
                self.assertTrue(row['eligible']);self.assertEqual(row['eligible'],end['sample']['eligible'])
                self.assertEqual(row['usage_generated_tokens'],20000)

    def test_24k_output_with_standard_input_fits_64k_context(self):
        suite = bench.Suite('http://localhost', '', 65536, 1, True, log=lambda _: None,
                            want_long_generation=True, long_generation_only=True,
                            generation_max_tokens=24576, generation_workload='varied-prose')
        with patch.object(bench, 'chat', return_value=response(generated=20000)) as chat:
            suite.run_long_generation()
        self.assertEqual(chat.call_count, 1)
        self.assertEqual(suite.out['long_generation']['max_tokens'], 24576)

    def test_custom_budget_requires_scope_and_known_sufficient_context(self):
        with self.assertRaises(ValueError):bench.Suite('', '',131072,1,True,generation_max_tokens=32768)
        for context in (None,0,65536):
            suite=bench.Suite('http://localhost','',context,1,True,log=lambda _:None,
                want_long_generation=True,long_generation_only=True,generation_max_tokens=32768)
            with patch.object(bench,'chat') as chat:suite.run_long_generation()
            chat.assert_not_called();self.assertIn('long-generation',suite.out['skipped'])

    def test_exact_generation_counts_and_streams_the_same_bytes(self):
        cases = ((lg.NEAR_CAPACITY_INPUT_CASE, 249857, lg.NEAR_CAPACITY_OUTPUT_TOKENS),
                 (lg.Q8_CROSSOVER_INPUT_CASE, 233600, lg.MAX_OUTPUT_TOKENS),
                 (lg.ALIGNED_CUT_INPUT_CASE, 196609, lg.MAX_OUTPUT_TOKENS))
        for case, target, cap in cases:
            with self.subTest(case=case):
                self.check_exact_generation_wire(case, target, cap)

    def check_exact_generation_wire(self, case, target, cap):
        accepted_payloads, streamed_payloads = [], []

        def open_request(request, timeout):
            body = json.loads(request.data)
            self.assertEqual(body['max_tokens'], cap)
            self.assertEqual(body['seed'], 11)
            self.assertTrue(body['chat_template_kwargs']['enable_thinking'])
            if request.full_url.endswith('/count_tokens'):
                self.assertLessEqual(timeout, 30)
                background = body['messages'][1]['content'].split('<background>\n')[1].split('\n</background>')[0]
                count = target - 8 + len(background)
                if count == target:
                    accepted_payloads.append(request.data)
                return io.BytesIO(json.dumps({'input_tokens': count}).encode())
            self.assertEqual(request.data, accepted_payloads[-1])
            streamed_payloads.append(request.data)
            raw = response()
            raw['usage']['prompt_tokens'] = raw['timings']['prompt_n'] = target
            line = dict(usage=raw['usage'], timings=raw['timings'], choices=[dict(
                finish_reason='stop', delta=dict(content=raw['text'], reasoning_content=raw['reasoning_text']))])
            return io.BytesIO(('data: ' + json.dumps(line) + '\n\ndata: [DONE]\n\n').encode())

        with tempfile.TemporaryDirectory() as tmp:
            journal_root = Path(tmp)
            suite = bench.Suite('http://localhost', '', 262144, 1, True, log=lambda _: None,
                want_long_generation=True, long_generation_only=True, generation_max_tokens=cap,
                generation_input_case=case, generation_sampling='qwen-thinking',
                generation_seed=11, workload_id='near-capacity-control',
                journal=bench.RequestJournal(journal_root, lambda text: text))
            with patch.object(bench, 'long_prompt', return_value='header\n' + 'q' * 32 + '\n\nquestion'), \
                    patch.object(bench.urllib.request, 'urlopen', side_effect=open_request):
                suite.run_long_generation()
            self.assertEqual(accepted_payloads, streamed_payloads)
            metadata = suite.out['long_generation']['long_generation_input']
            self.assertEqual((metadata['case'], metadata['target_input_tokens']), (case, target))
            self.assertEqual(len(streamed_payloads), 2)
            self.assertNotEqual(streamed_payloads[0], streamed_payloads[1])
            events = [json.loads(line) for line in (journal_root / 'requests.jsonl').read_text().splitlines()]
            for i, payload in enumerate(streamed_payloads):
                proof, start, result = events[i * 3:(i + 1) * 3]
                digest = hashlib.sha256(payload).hexdigest()
                self.assertEqual(proof['proof']['counted_input_tokens'], target)
                self.assertEqual(proof['proof']['body_sha256'], digest)
                self.assertEqual(start['request_sha256'], digest)
                self.assertEqual(result['sample']['request_sha256'], digest)
                self.assertTrue(result['sample']['eligible'])
                self.assertEqual(result['sample']['usage_generated_tokens'], 1152)

    def test_near_capacity_generation_admission_rejects_unfit_context_or_no_exact_count(self):
        case = lg.NEAR_CAPACITY_INPUT_CASE
        cap = lg.NEAR_CAPACITY_OUTPUT_TOKENS
        cli = ['--long-generation-input-case', case, '--long-generation-max-tokens', str(cap)]
        with self.assertRaises(SystemExit):
            bench.parse_arguments(['--long-generation', *cli])
        args = bench.parse_arguments(['--long-generation-only', *cli])
        self.assertEqual((args.long_generation_input_case, args.long_generation_max_tokens), (case, cap))
        self.assertEqual(bench.parse_arguments([]).long_generation_max_tokens, lg.MAX_OUTPUT_TOKENS)

        options = dict(want_long_generation=True, long_generation_only=True,
                       generation_max_tokens=cap, generation_input_case=case, log=lambda _: None)
        required = lg.NEAR_CAPACITY_INPUT_TOKENS + cap + lg.PREFLIGHT_CONTEXT_RESERVE
        for context in (None, required - 1):
            suite = bench.Suite('http://localhost', '', context, 1, True, **options)
            with patch.object(bench, 'count_chat_body_tokens') as count, patch.object(bench, 'chat') as chat:
                suite.run_long_generation()
            count.assert_not_called()
            chat.assert_not_called()
        suite = bench.Suite('http://localhost', '', required, 1, True, **options)
        with patch.object(bench, 'long_prompt', return_value='header\nlimited\n\nquestion'), \
                patch.object(bench, 'count_chat_body_tokens', return_value=lg.NEAR_CAPACITY_INPUT_TOKENS - 1), \
                patch.object(bench, 'chat') as chat:
            with self.assertRaisesRegex(bench.EngineRequestError, 'exact count'):
                suite.run_long_generation()
        chat.assert_not_called()

    def test_exact_generation_refuses_changed_pinned_body_before_stream(self):
        case = lg.Q8_CROSSOVER_INPUT_CASE
        sha = '0' * 64
        args = ['--long-generation-only', '--runs', '1', '--long-generation-input-case', case,
                '--long-generation-body-sha256', sha]
        with patch('sys.stderr', io.StringIO()), self.assertRaises(SystemExit):
            bench.parse_arguments(args)
        parsed = bench.parse_arguments([*args, '--long-generation-workload', 'regular-code'])
        self.assertEqual(parsed.long_generation_body_sha256, [sha])
        suite = bench.Suite('http://localhost', '', 262144, 1, True, log=lambda _: None,
            want_long_generation=True, long_generation_only=True, generation_input_case=case,
            generation_workload='regular-code', generation_body_hashes=[sha])
        counted = ([], b'{}'), {'counted_input_tokens': 233600}
        with patch.object(bench, 'long_prompt', return_value='header\nfiller\n\nquestion'), \
                patch.object(suite, 'exact_generation_payload', return_value=counted), \
                patch.object(bench, 'chat') as chat:
            with self.assertRaisesRegex(bench.EngineRequestError, 'expected SHA-256'):
                suite.run_long_generation()
        chat.assert_not_called()

    def test_near_capacity_generation_selects_the_recorded_warmup_history(self):
        for case, standard in ((lg.NEAR_CAPACITY_INPUT_CASE, False), (lg.NEAR_CAPACITY_INPUT_CASE, True),
                               (lg.Q8_CROSSOVER_INPUT_CASE, False), (lg.Q8_CROSSOVER_INPUT_CASE, True),
                               (lg.ALIGNED_CUT_INPUT_CASE, True),
                               (lg.SPLIT_INPUT_CASE, False), (lg.STANDARD_INPUT_CASE, False)):
            with self.subTest(case=case, standard_warmup=standard):
                suite = bench.Suite('http://localhost', '', 262144, 1, True, log=lambda _: None,
                    want_long_generation=True, long_generation_only=True, generation_input_case=case,
                    standard_warmup=standard)
                with patch.object(suite, 'request') as request, patch.object(suite, 'calibrate') as calibrate, \
                        patch.object(suite, 'run_long_generation'):
                    suite.run()
                phases = [call.args[0] for call in request.call_args_list]
                if case in lg.EXACT_INPUT_CASES and not standard:
                    self.assertEqual(phases, ['warm-up/chat'])
                    calibrate.assert_not_called()
                else:
                    self.assertEqual(phases, ['warm-up/chat', 'warm-up/prompt'])
                    calibrate.assert_called_once()
                if case in lg.EXACT_INPUT_CASES:
                    expected = 'standard' if standard else 'chat-only'
                    self.assertEqual(suite.generation_case_metadata()['long_generation_input']['warmup'], expected)
        options = ['--long-generation-only', '--standard-warmup']
        for case in lg.EXACT_INPUT_CASES:
            self.assertTrue(bench.parse_arguments(
                [*options, '--long-generation-input-case', case]).standard_warmup)
        with patch('sys.stderr', io.StringIO()), self.assertRaises(SystemExit):
            bench.parse_arguments(options)

    def test_warmup_only_gates_every_request_without_entering_generation(self):
        with patch('sys.stderr', io.StringIO()), self.assertRaises(SystemExit):
            bench.parse_arguments(['--warmup-only'])
        args = bench.parse_arguments(['--long-generation-only', '--warmup-only', '--profile-request-gates'])
        self.assertEqual(args.mode, 'warmup-only')
        for case, requests in (
            (lg.NEAR_CAPACITY_INPUT_CASE, [('warm-up/chat', None)]),
            (lg.SPLIT_INPUT_CASE, [('warm-up/chat', None), ('calibration', 200),
                                  ('calibration', 800), ('warm-up/prompt', None)]),
        ):
            with self.subTest(case=case):
                events = []
                def reply(*args, **kwargs):
                    events.append(('http-complete',))
                    return response(generated=24)
                suite = bench.Suite('http://localhost', '', 262144, 1, True, log=lambda _: None,
                    want_long_generation=True, long_generation_only=True, generation_input_case=case,
                    warmup_only=True, request_gate=lambda *event: events.append(event))
                with patch.object(bench, 'chat', side_effect=reply), patch.object(suite, 'run_long_generation') as long_run:
                    out = suite.run()
                long_run.assert_not_called()
                self.assertNotIn('long_generation', out)
                expected = []
                for phase, run in requests:
                    expected.extend([('begin', phase, run), ('http-complete',), ('end', phase, run)])
                self.assertEqual(events, expected)

    def test_different_output_budgets_cannot_be_compared(self):
        metric={'median':10,'min':10,'max':10,'n':3}
        result={'machine':{},'complete':True,'comparison_identity':{
            'workload':{'nonce':'budget-control','nonce_policy':'fixed-id'},
            'long_generation_max_tokens':16384},'results':{
            'long_generation':{'workloads':{'regular-code':{'decode_tps':metric,'eligible_runs':3}}}}}
        other=json.loads(json.dumps(result));other['comparison_identity']['long_generation_max_tokens']=32768
        comparison=bench.compare_table(result,other)
        self.assertIn('not comparable',comparison);self.assertNotIn('+0.0%',comparison)

    def test_long_generation_gate_blocks_before_http_and_excludes_warmups(self):
        events=[]
        def gate(stage,phase,run):
            events.append((stage,phase,run))
            if stage=='begin':raise RuntimeError('small route not qualified')
        suite=bench.Suite('http://localhost','',131072,1,True,long_generation_only=True,
            want_long_generation=True,request_gate=gate)
        with patch.object(bench,'chat',return_value=response()) as chat:
            suite.request('warm-up/chat',None,None,[],24,True)
            self.assertEqual(events,[])
            with self.assertRaisesRegex(RuntimeError,'small route not qualified'):
                suite.request('long-generation/regular-code',0,None,[],16384,True)
            self.assertEqual(chat.call_count,1)
        self.assertEqual(events,[('begin','long-generation/regular-code',0)])
        events.clear()
        suite.request_gate=lambda stage,phase,run:events.append(stage)
        with patch.object(bench,'chat',side_effect=RuntimeError('stream failed')):
            with self.assertRaisesRegex(RuntimeError,'stream failed'):
                suite.request('long-generation/regular-code',0,None,[],16384,True)
        self.assertEqual(events,['begin','end'])

    def test_profile_gates_exclude_warmup_and_wrap_complete_request(self):
        events=[]
        suite=bench.Suite('http://localhost','',131072,1,True,log=lambda _:None,prefill_only=True,
            prefill_tokens=32768,request_gate=lambda stage,phase,run:events.append(stage))
        def reply(*args,**kwargs):
            events.append('http-complete')
            return response(generated=24)
        with patch.object(bench,'chat',side_effect=reply):
            suite.request('chat/warmup',0,None,[{'role':'user','content':'short'}],24,True)
            self.assertEqual(events,['http-complete']);events.clear()
            suite.request('prefill-only',0,None,[{'role':'user','content':'long'}],24,True)
        self.assertEqual(events,['begin','http-complete','end'])

    def test_profile_begin_failure_never_sends_http_and_failure_still_ends(self):
        events=[]
        def gate(stage,phase,run):
            events.append(stage)
            if stage=='begin':raise RuntimeError('owner unavailable')
        suite=bench.Suite('http://localhost','',131072,1,True,prefill_only=True,request_gate=gate)
        with patch.object(bench,'chat') as chat:
            with self.assertRaisesRegex(RuntimeError,'owner unavailable'):
                suite.request('prefill-only',0,None,[],24,True)
            chat.assert_not_called()
        self.assertEqual(events,['begin'])
        events.clear();suite.request_gate=lambda stage,phase,run:events.append(stage)
        with patch.object(bench,'chat',side_effect=RuntimeError('stream failure')):
            with self.assertRaisesRegex(RuntimeError,'stream failure'):
                suite.request('prefill-only',0,None,[],24,True)
        self.assertEqual(events,['begin','end'])

    def test_larger_prefill_checks_context_before_sending_and_keeps_actual_counts(self):
        for minimum in (54613, 98304, 131072):
            required = minimum * 5 // 4 + 24 + 256
            with self.subTest(minimum=minimum):
                too_small = bench.Suite("http://localhost", "", required - 1, 1, False,
                                        log=lambda _: None, prefill_only=True, prefill_tokens=minimum)
                with patch.object(bench, "chat") as chat:
                    with self.assertRaises(bench.EngineRequestError):
                        too_small.run_prefill_only()
                    chat.assert_not_called()

                # Actual engine counts may differ from the construction target.
                # Qualification must keep those counts, thinking and zero reuse.
                raw = response(generated=24)
                actual = minimum + 17
                raw["usage"]["prompt_tokens"] = actual
                raw["timings"]["prompt_n"] = actual
                suite = bench.Suite("http://localhost", "", required, 1, False,
                                    log=lambda _: None, prefill_only=True, prefill_tokens=minimum)
                with patch.object(bench, "chat", return_value=raw) as chat, \
                     patch.object(suite, "prefill_prompt", return_value="fixed test prompt"):
                    suite.run_prefill_only()
                self.assertEqual(chat.call_count, 2)  # short warmup and one long request
                self.assertTrue(all(call.args[3] == 24 and call.args[4] is True
                                    for call in chat.call_args_list))
                result = suite.out["prefill_only"]
                self.assertTrue(result["complete"])
                self.assertEqual(result["eligible_runs"], 1)
                self.assertEqual(result["requests"][0]["actual_read_tokens"], actual)

    def test_streamed_reasoning_uses_completion_usage(self):
        events = [{"choices": [{"delta": {"reasoning_content": "thinking"}}]},
                  {"choices": [{"delta": {"content": "answer "*100}}]},
                  {"choices": [{"delta": {}, "finish_reason": "length"}],
                   "usage": response()["usage"], "timings": response()["timings"]}]
        wire = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events) + b"data: [DONE]\n\n"
        with patch.object(bench.urllib.request, "urlopen", return_value=io.BytesIO(wire)) as request, \
             patch.object(bench.time, "monotonic_ns", side_effect=[10,20,30]):
            raw = bench.chat("http://localhost", "", [{"role": "user", "content": "task"}], lg.MAX_OUTPUT_TOKENS, True,
                             request_overrides={"chat_template_kwargs": {"enable_thinking": True},
                                                "reasoning_budget_tokens": 0})
        body = json.loads(request.call_args.args[0].data)
        self.assertEqual(body["max_tokens"], lg.MAX_OUTPUT_TOKENS)
        self.assertTrue(body["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(raw["text"], "answer "*100)
        self.assertEqual(raw["reasoning_text"], "thinking")
        self.assertEqual(bench.digest(raw)["generated_tokens"], 1152)
        self.assertTrue(lg.sample_eligibility(raw, bench.digest(raw))["eligible"])
        self.assertEqual(bench.digest(raw)['client_interval'],dict(request_begin_monotonic_ns=10,
            first_output_monotonic_ns=20,request_end_monotonic_ns=30))

    def test_short_missing_usage_counters_and_truncated_stream_are_ineligible(self):
        for change in ({"usage": {}}, {"done_received": False}, {"finish_reason": "tool_calls"}, {"text": ""}):
            raw = response()
            raw.update(change)
            self.assertFalse(lg.sample_eligibility(raw, bench.digest(raw))["eligible"])
        for generated in (0, 128, 1023, lg.MAX_OUTPUT_TOKENS+1):
            raw = response(generated=generated)
            self.assertFalse(lg.sample_eligibility(raw, bench.digest(raw))["eligible"])
        for offered, accepted in ((0, 0), (200, 100), (1000, 1001), (None, None)):
            raw = response(offered=offered, accepted=accepted)
            result = lg.sample_eligibility(raw, bench.digest(raw))
            self.assertFalse(result["eligible"])
            if offered == 0:
                self.assertIsNone(result["acceptance_rate"])

    def test_real_word_list_survives_and_workloads_alternate(self):
        calls = []

        def chat(_base, _key, messages, cap, think, **kwargs):
            task = messages[-1]["content"]
            calls.append(task)
            background = task.split("<background>\n")[1].split("\n</background>")[0]
            self.assertGreater(len(background.split()), 30000)
            self.assertNotIn("Summarize what kinds", task)
            self.assertEqual(think, lg.THINKING)
            self.assertEqual(cap, lg.MAX_OUTPUT_TOKENS)
            return response(accepted=1200 if "regular-code" in task else 320)

        suite = bench.Suite("http://localhost", "", 262144, 3, False, log=lambda _: None)
        suite.tokens_per_word = 1
        with patch.object(bench, "chat", side_effect=chat):
            suite.run_long_generation()
        out = suite.out["long_generation"]
        self.assertEqual([x["workload"] for x in out["order"]],
                         ["regular-code", "varied-prose", "varied-prose", "regular-code",
                          "regular-code", "varied-prose"])
        self.assertTrue(out["classification"]["qualified"])
        self.assertEqual(out["workloads"]["regular-code"]["pooled_acceptance_rate"], .75)
        self.assertEqual(len(set(calls)), 6)
        # Neither a one-run screening nor uniformly high agreement qualifies as a strong/weak pair.
        self.assertFalse(lg.classify_pair(out["workloads"], 1)["qualified"])
        for row in out["workloads"]["varied-prose"]["requests"]:
            row["acceptance_rate"] = .75
        self.assertFalse(lg.classify_pair(out["workloads"], 3)["qualified"])

    def test_zero_draft_throughput_mode_keeps_requests_and_agreement_separate(self):
        bodies=[]
        for speed_only in (False,True):
            captured=[]
            def chat(_base,_key,messages,cap,think,**kwargs):
                captured.append((messages,cap,think,kwargs))
                return response(offered=0,accepted=0)
            suite=bench.Suite('http://localhost','',131072,3,True,log=lambda _:None,
                want_long_generation=True,long_generation_only=True,generation_speed_only=speed_only,
                workload_id='mtp-net-control')
            with patch.object(bench,'chat',side_effect=chat):suite.run_long_generation()
            bodies.append(captured)
            self.assertEqual(bool(suite.out['failures']),not speed_only)
            result=suite.out['long_generation'];self.assertFalse(result['classification']['qualified'])
            for case in result['workloads'].values():
                self.assertEqual(case['eligible_runs'],0);self.assertEqual(case['speed_eligible_runs'],3)
                for sample in case['requests']:
                    self.assertFalse(sample['agreement_eligible']);self.assertIsNone(sample['acceptance_rate'])
        self.assertEqual(bodies[0],bodies[1])

    def test_throughput_mode_rejects_corrupt_counters_and_wrong_scope(self):
        for offered,accepted in [(None,None),(0,1),(-1,0),(True,0)]:
            raw=response(offered=offered,accepted=accepted);sample=bench.digest(raw)
            sample.update(lg.sample_eligibility(raw,sample))
            self.assertFalse(lg.run_eligible(sample,True))
        with self.assertRaises(ValueError):
            bench.Suite('http://localhost','',131072,1,True,generation_speed_only=True)

    def test_selected_long_generation_dispatch_keeps_thinking_and_cannot_qualify_pair(self):
        for selected in lg.WORKLOADS:
            with self.subTest(selected=selected):
                suite = bench.Suite("http://localhost", "", 262144, 3, False, log=lambda _: None,
                                    want_long_generation=True, long_generation_only=True,
                                    generation_workload=selected, workload_id="cpu-overhead")
                raw = response(accepted=1200 if selected == "regular-code" else 320)
                with patch.object(bench, "chat", return_value=raw) as chat:
                    suite.run_long_generation()
                self.assertEqual(chat.call_count, 3)
                for call in chat.call_args_list:
                    self.assertIn(" " + selected + " run ", call.args[2][-1]["content"])
                    self.assertEqual(call.args[3], lg.MAX_OUTPUT_TOKENS)
                    self.assertIs(call.args[4], True)
                    self.assertEqual(call.kwargs["request_overrides"], {
                        "chat_template_kwargs": {"enable_thinking": True}, "reasoning_budget_tokens": 0})
                out = suite.out["long_generation"]
                self.assertEqual(out["selected_workloads"], [selected])
                self.assertTrue(out["diagnostic_subset"])
                self.assertEqual(out["workloads"][selected]["eligible_runs"], 3)
                other = next(name for name in lg.WORKLOADS if name != selected)
                self.assertEqual(out["workloads"][other]["requests"], [])
                self.assertFalse(out["classification"]["qualified"])
        with self.assertRaises(ValueError):
            bench.Suite("http://localhost", "", 262144, 1, False, generation_workload="regular-code")

    def test_agent_replays_actual_model_answers(self):
        snapshots = []

        def chat(_base, _key, messages, _cap, *_args, **_kwargs):
            snapshots.append(json.loads(json.dumps(messages)))
            r = response(generated=40)
            r["text"] = f"actual answer {len(snapshots)}"
            r["finish_reason"] = "stop"
            return r

        suite = bench.Suite("http://localhost", "", 262144, 1, False, log=lambda _: None)
        with patch.object(suite, "agent_files", return_value=[("public.txt", "file")]*bench.AGENT_TURNS), \
                patch.object(bench, "chat", side_effect=chat):
            suite.run_agent()
        self.assertEqual(len(snapshots), 6)
        self.assertEqual(snapshots[1][2], {"role": "assistant", "content": "actual answer 1", "reasoning_content": "reasoning"})
        sample = suite.out["agent"]["session_samples"][0]
        self.assertTrue(sample["complete"])
        self.assertEqual(sample["generated_tokens"], 240)
        self.assertEqual(sample["acceptance_rate"], .75)

    def test_agent_truncation_and_changed_workload_cannot_qualify(self):
        suite = bench.Suite("http://localhost", "", 262144, 1, False, log=lambda _: None)
        raw = response(generated=40)
        raw["done_received"] = False
        with patch.object(suite, "agent_files", return_value=[("public.txt", "file")]*bench.AGENT_TURNS), \
                patch.object(bench, "chat", return_value=raw):
            suite.run_agent()
        self.assertFalse(suite.out["agent"]["session_samples"][0]["complete"])
        metric = {"median": 10, "min": 10, "max": 10, "n": 3}
        common = {"chat": {}, "prompts": {}, "agent": {}, "clients": {}}
        old = {"machine": {}, "results": {**common, "long_generation": {
            "workload_version": 1, "workloads": {"regular-code": {"decode_tps": metric}}}}}
        new = {"machine": {}, "results": {**common, "long_generation": {
            "workload_version": 2, "workloads": {"regular-code": {"decode_tps": metric}}}}}
        table = bench.compare_table(old, new)
        self.assertIn("regular-code long decode", table)
        self.assertNotIn("+0.0%", table)
        self.assertIn("not comparable", table)


class SplitGenerationTest(unittest.TestCase):
    def suite(self, **kwargs):
        return bench.Suite("http://localhost", "", 131072, 1, True, log=lambda _: None,
            want_long_generation=True, long_generation_only=True,
            generation_input_case=lg.SPLIT_INPUT_CASE, workload_id="split-continuation", **kwargs)

    def raw_and_proof(self, count=98304):
        raw = response()
        raw["usage"]["prompt_tokens"] = raw["timings"]["prompt_n"] = count
        raw["request_sha256"] = "a" * 64
        proof = dict(input_case=lg.SPLIT_INPUT_CASE, body_sha256=raw["request_sha256"], counted_input_tokens=count)
        return raw, proof

    def test_split_actual_bounds_and_direct_engine_read_count_are_required(self):
        for n in (90114, 98304, 114432):
            raw, proof = self.raw_and_proof(n)
            self.assertTrue(lg.split_sample_eligibility(raw, bench.digest(raw), proof, context=131072)["eligible"])
        for n in (90113, 114433, 117490):
            raw, proof = self.raw_and_proof(n)
            self.assertFalse(lg.split_sample_eligibility(raw, bench.digest(raw), proof, context=131072)["speed_eligible"])
        for read in (None, True, 98303):
            raw, proof = self.raw_and_proof()
            raw["timings"]["prompt_n"] = read
            self.assertFalse(lg.split_sample_eligibility(raw, bench.digest(raw), proof, context=131072)["speed_eligible"])
        for context in (None, True, "131072", 114943):
            raw, proof = self.raw_and_proof()
            self.assertFalse(lg.split_sample_eligibility(raw, bench.digest(raw), proof, context=context)["speed_eligible"])

    def test_split_rejects_changed_count_body_reuse_and_clocks(self):
        for field, bad in (("body_sha256", "b" * 64), ("body_sha256", "fixture"),
                           ("counted_input_tokens", 98305), ("input_case", lg.STANDARD_INPUT_CASE)):
            raw, proof = self.raw_and_proof(); proof[field] = bad
            self.assertFalse(lg.split_sample_eligibility(raw, bench.digest(raw), proof, context=131072)["eligible"])
        for field in ("prompt_ms", "prompt_per_second", "predicted_ms", "predicted_per_second"):
            for bad in (True, None, 0, float("nan"), float("inf")):
                raw, proof = self.raw_and_proof(); raw["timings"][field] = bad
                self.assertFalse(lg.split_sample_eligibility(raw, bench.digest(raw), proof, context=131072)["speed_eligible"])
        for cached in (None, 1):
            raw, proof = self.raw_and_proof();raw["usage"]["prompt_tokens_details"]["cached_tokens"] = cached
            self.assertFalse(lg.split_sample_eligibility(raw, bench.digest(raw), proof, context=131072)["speed_eligible"])

    def test_split_keeps_answer_thinking_usage_and_mtp_eligibility(self):
        for field, bad in (("text", ""), ("reasoning_text", ""), ("done_received", False), ("finish_reason", "tool_calls")):
            raw, proof = self.raw_and_proof(); raw[field] = bad
            self.assertFalse(lg.split_sample_eligibility(raw, bench.digest(raw), proof, context=131072)["speed_eligible"])
        raw, proof = self.raw_and_proof();raw["usage"]["completion_tokens"] = 1023
        self.assertFalse(lg.split_sample_eligibility(raw, bench.digest(raw), proof, context=131072)["eligible"])
        raw, proof = self.raw_and_proof();raw["timings"].update(draft_n=0, draft_n_accepted=0)
        result = lg.split_sample_eligibility(raw, bench.digest(raw), proof, context=131072)
        self.assertTrue(lg.run_eligible(result | bench.digest(raw), True))
        self.assertFalse(result["agreement_eligible"]);self.assertIsNone(result["acceptance_rate"])
        self.assertFalse(result["native_route_qualified"])

    def test_split_count_and_timed_http_bodies_and_journal_match(self):
        events = []
        def open_request(request, timeout):
            body = json.loads(request.data)
            counting = request.full_url.endswith("/count_tokens")
            events.append(("count" if counting else "timed", request.data))
            self.assertEqual(body["max_tokens"], 16384)
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})
            self.assertEqual(body["reasoning_effort"], "xhigh")
            self.assertEqual(body["reasoning_budget_tokens"], 0)
            self.assertIn("split-continuation]", body["messages"][-1]["content"])
            if counting:
                self.assertEqual(timeout, 30)
                return io.BytesIO(json.dumps({"input_tokens": 98304}).encode())
            raw, _ = self.raw_and_proof()
            if "varied-prose" in body["messages"][-1]["content"]:
                raw["timings"]["draft_n_accepted"] = 320
            result = dict(choices=[dict(delta=dict(content=raw["text"], reasoning_content=raw["reasoning_text"]), finish_reason="stop")],
                usage=raw["usage"], timings=raw["timings"])
            return io.BytesIO(("data: " + json.dumps(result) + "\n\ndata: [DONE]\n").encode())
        with tempfile.TemporaryDirectory() as tmp:
            journal = bench.RequestJournal(Path(tmp), lambda s: s)
            suite = self.suite(journal=journal);suite.runs = 3
            with patch.object(bench.urllib.request, "urlopen", side_effect=open_request):
                suite.run_long_generation()
            result = suite.out["long_generation"]
            self.assertEqual(result["workload_version"], "split-v1")
            self.assertEqual(result["minimum_input_tokens"], 90114)
            self.assertEqual(result["target_input_tokens"], 98304)
            self.assertTrue(result["complete"]);self.assertTrue(result["classification"]["qualified"])
            self.assertEqual([kind for kind, _ in events], ["count", "timed"] * 6)
            bodies = []
            for counted, timed in zip(events[::2], events[1::2]):
                self.assertEqual(counted[1], timed[1]);bodies.append(timed[1])
            self.assertEqual(len(set(bodies)), 6)
            journal.state(complete=True, terminal="complete")
            self.assertTrue(bench.verify_request_journal(tmp)["complete"])
            rows = [json.loads(line) for line in (Path(tmp) / "requests.jsonl").read_text().splitlines()]
            starts = [r for r in rows if r["kind"] == "start"]
            ends = [r for r in rows if r["kind"] == "result"]
            for begin, end in zip(starts, ends):
                self.assertEqual(begin["input_case"], lg.SPLIT_INPUT_CASE)
                sample = end["sample"]
                self.assertEqual(begin["request_sha256"], sample["count_preflight_body_sha256"])
                self.assertEqual(sample["request_sha256"], begin["request_sha256"])
                self.assertTrue(sample["eligible"])

    def test_split_count_failure_stops_before_inference_without_repair(self):
        for value in (90000, 114433):
            suite = self.suite()
            with patch.object(bench, "count_chat_body_tokens", return_value=value) as count, patch.object(bench, "chat") as chat:
                with self.assertRaises(bench.EngineRequestError):suite.run_long_generation()
            self.assertEqual(count.call_count, 1);chat.assert_not_called()
            self.assertFalse(suite.out["long_generation"]["complete"])
            self.assertIn("terminal_failure", suite.out)
            rendered = bench.render_readme(dict(machine={}, results=suite.out,
                params=dict(mode="suite", runs=1, think=True, command="split-case", started_server=False),
                date="2026-10-31", elapsed_s=0, complete=False))
            self.assertIn("count-only preflight failed", rendered)

    def test_split_actual_mismatch_stops_before_the_next_request(self):
        suite = self.suite();suite.runs = 3
        raw, _ = self.raw_and_proof();raw["request_sha256"] = "b" * 64
        with patch.object(bench, "count_chat_body_tokens", return_value=98304) as count, patch.object(bench, "chat", return_value=raw) as chat:
            with self.assertRaises(bench.EngineRequestError):suite.run_long_generation()
        self.assertEqual(count.call_count, 1);self.assertEqual(chat.call_count, 1)
        self.assertFalse(suite.out["long_generation"]["complete"])
        self.assertEqual(len(suite.out["long_generation"]["workloads"]["regular-code"]["requests"]), 1)

    def test_split_interrupt_keeps_request_identity_and_partial_sample(self):
        suite = self.suite();raw, _ = self.raw_and_proof()
        raw.update(_interrupted=KeyboardInterrupt(), done_received=False)
        def interrupted(_base, _key, messages, cap, think, **kwargs):
            body = bench.chat_body(messages, cap, think, request_overrides=kwargs["request_overrides"])
            raw["request_sha256"] = hashlib.sha256(json.dumps(body).encode()).hexdigest()
            return raw
        with patch.object(bench, "count_chat_body_tokens", return_value=98304), patch.object(bench, "chat", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):suite.run_long_generation()
        self.assertFalse(suite.out["long_generation"]["complete"])
        rows = suite.out["request_samples"];self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["sample"]["input_case"], lg.SPLIT_INPUT_CASE)
        self.assertFalse(rows[0]["sample"]["speed_eligible"])

    def test_default_version_keeps_its_body_and_eligibility_without_count_preflight(self):
        suite = bench.Suite("", "", 131072, 1, True, log=lambda _: None, workload_id="not-in-standard-prompt")
        with patch.object(bench, "count_chat_body_tokens") as count, patch.object(bench, "chat", return_value=response()) as chat:
            suite.run_long_generation()
        count.assert_not_called()
        self.assertEqual(suite.generation_case_metadata(), {})
        self.assertEqual(suite.out["long_generation"]["workload_version"], lg.WORKLOAD_VERSION)
        self.assertEqual(suite.out["long_generation"]["target_input_tokens"], 33792)
        for call in chat.call_args_list:
            self.assertIn(f"[long-generation-v{lg.WORKLOAD_VERSION} ", call.args[2][-1]["content"])
            self.assertNotIn("not-in-standard-prompt", call.args[2][-1]["content"])

    def test_split_identity_distinguishes_geometry_and_fixed_nonce(self):
        suite = self.suite();identity = suite.generation_case_metadata()
        contract = identity["long_generation_input"]
        self.assertEqual(contract["workload"]["nonce"], "split-continuation")
        self.assertEqual(contract["selected_workloads"], list(lg.WORKLOADS))
        self.assertEqual(set(contract["instructions_sha256"]), set(lg.WORKLOADS))
        metric = {"median": 10, "min": 10, "max": 10, "n": 3}
        a = dict(machine={}, complete=True, comparison_identity=dict(workload=suite.workload_identity(), **identity),
            results={"long_generation": {"workloads": {"regular-code": {"decode_tps": metric, "eligible_runs": 3}}}})
        for key, value in (("target_input_tokens", 33792), ("version", 4), ("case", lg.STANDARD_INPUT_CASE)):
            b = json.loads(json.dumps(a));b["comparison_identity"]["long_generation_input"][key] = value
            self.assertIn("not comparable", bench.compare_table(a, b))
        with self.assertRaises(ValueError):
            bench.Suite("", "", 131072, 1, True, generation_input_case=lg.SPLIT_INPUT_CASE)


class MethodsDossierTest(unittest.TestCase):
    def suite(self, journal=None):
        return bench.Suite("http://localhost", "", 262144, 1, True, log=lambda _: None,
            want_long_generation=True, long_generation_only=True, journal=journal,
            generation_input_case=lg.DOSSIER_INPUT_CASE, workload_id="methods-screen")

    def test_methods_dossier_counts_and_sends_one_identical_thinking_body(self):
        bodies = []

        def open_request(request, timeout):
            bodies.append(request.data)
            body = json.loads(request.data)
            self.assertEqual(body["reasoning_effort"], "xhigh")
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": True})
            self.assertEqual(body["messages"], lg.methods_dossier_messages(0, "methods-screen"))
            if request.full_url.endswith("/count_tokens"):
                return io.BytesIO(b'{"input_tokens":33800}')
            raw = response()
            raw["usage"]["prompt_tokens"] = raw["timings"]["prompt_n"] = 33800
            result = dict(choices=[dict(delta=dict(content=raw["text"], reasoning_content=raw["reasoning_text"]),
                                       finish_reason="stop")], usage=raw["usage"], timings=raw["timings"])
            return io.BytesIO(("data: " + json.dumps(result) + "\n\ndata: [DONE]\n").encode())

        with tempfile.TemporaryDirectory() as tmp:
            journal = bench.RequestJournal(Path(tmp), lambda s: s)
            suite = self.suite(journal)
            with patch.object(bench.urllib.request, "urlopen", side_effect=open_request):
                suite.run_long_generation()
            journal.state(complete=True, terminal="complete")
            self.assertTrue(bench.verify_request_journal(tmp)["complete"])
        counted, timed = bodies
        self.assertEqual(counted, timed)
        self.assertNotEqual(lg.methods_dossier_messages(0, "other-run"), json.loads(timed)["messages"])
        result = suite.out["long_generation"]
        self.assertEqual(result["workload_version"], "methods-v1")
        self.assertTrue(result["diagnostic_subset"])
        self.assertEqual(result["selected_workloads"], ["varied-prose"])
        sample, = result["workloads"]["varied-prose"]["requests"]
        self.assertEqual(sample["input_case"], lg.DOSSIER_INPUT_CASE)
        self.assertTrue(sample["eligible"])

    def test_dossier_accepts_one_digest_per_run_with_implicit_workload(self):
        args = ["--long-generation-only", "--runs", "2", "--long-generation-input-case", lg.DOSSIER_INPUT_CASE,
                "--long-generation-body-sha256", "a" * 64]
        with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            bench.parse_arguments(args)
        parsed = bench.parse_arguments([*args, "--long-generation-body-sha256", "b" * 64])
        self.assertEqual(parsed.long_generation_body_sha256, ["a" * 64, "b" * 64])
        with self.assertRaises(ValueError):
            lg.validate_exact_body_hashes(["g" * 64], lg.DOSSIER_INPUT_CASE, "varied-prose", 1)
        with self.assertRaises(ValueError):
            lg.validate_exact_body_hashes(["a" * 64], lg.STANDARD_INPUT_CASE, "varied-prose", 1)

    def test_dossier_refuses_wrong_body_hash_before_streaming(self):
        suite = bench.Suite("http://localhost", "", 65536, 1, True, log=lambda _: None,
            want_long_generation=True, long_generation_only=True, workload_id="fixed",
            generation_input_case=lg.DOSSIER_INPUT_CASE, generation_body_hashes=["0" * 64])
        with patch.object(bench, "count_chat_body_tokens", return_value=33800) as count, \
                patch.object(bench, "chat") as chat:
            with self.assertRaisesRegex(bench.EngineRequestError, "expected SHA-256"):
                suite.run_long_generation()
            self.assertIsInstance(count.call_args.args[2], bytes)
            chat.assert_not_called()

    def test_methods_dossier_outside_its_bounds_does_not_generate(self):
        for count in (32767, 40961):
            with patch.object(bench, "count_chat_body_tokens", return_value=count), patch.object(bench, "chat") as chat:
                with self.assertRaises(bench.EngineRequestError):
                    self.suite().run_long_generation()
                chat.assert_not_called()


@unittest.skipUnless(os.environ.get('STRATA_BENCH_REAL_PACK'), 'optional pinned real tokenizer fixture')
class RealPackExactCounts(unittest.TestCase):
    def check_continuation_body(self, base, service, openai_to_messages):
        class CountedBodyReady(Exception):
            pass

        for workload in lg.WORKLOADS:
            with self.subTest(workload=workload):
                suite = bench.Suite(base, '', 262144, 1, True, log=lambda _: None,
                    want_long_generation=True, long_generation_only=True,
                    generation_input_case=lg.NEAR_CAPACITY_INPUT_CASE,
                    generation_max_tokens=lg.NEAR_CAPACITY_OUTPUT_TOKENS, generation_workload=workload,
                    workload_id='dflash2_prefill_mode16_continuation_v1')
                with patch.object(bench, 'chat', side_effect=CountedBodyReady) as chat:
                    with self.assertRaises(CountedBodyReady):
                        suite.run_long_generation()
                chat.assert_called_once()
                wire = chat.call_args.kwargs['payload']
                body = json.loads(wire)
                proof = suite.frozen_generation_inputs[('long-generation/' + workload, 0)]
                normalized, tools, kwargs = openai_to_messages(service.with_shared(body, 'openai'))
                ids = service.encode_prompt(normalized, tools, kwargs, store=False)
                digest = hashlib.sha256(wire).hexdigest()
                self.assertEqual(len(ids), lg.NEAR_CAPACITY_INPUT_TOKENS)
                self.assertEqual(proof['counted_input_tokens'], len(ids))
                self.assertEqual(proof['body_sha256'], digest)
                self.assertLessEqual(proof['count_requests'], 32)
                self.assertEqual(body['max_tokens'], lg.NEAR_CAPACITY_OUTPUT_TOKENS)
                self.assertEqual(body['chat_template_kwargs'], {'enable_thinking': True})
                self.assertLessEqual(len(ids) + body['max_tokens'] + lg.PREFLIGHT_CONTEXT_RESERVE, 262144)
                print('EXACT_REAL_PACK ' + json.dumps(dict(workload=workload, rendered_input_tokens=len(ids),
                    count_requests=proof['count_requests'], body_sha256=digest,
                    native_engine_executed=False, physical_engine_rows_qualified=False)), flush=True)

    def test_boundary_bodies_with_real_tokenizer_without_inference(self):
        import threading
        import strata_tokenizer as ST
        from serve.frontend import ChatTemplate, openai_to_messages
        from serve.server import MockEngine, Service, Server, make_handler, host_names_for
        folder=Path(os.environ['STRATA_BENCH_REAL_PACK'])/'tokenizer'
        names=['vocab.json','merges.txt','token_type.json','tokenizer.json','chat_template.jinja']
        def snapshot():
            return {name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in names}
        before=snapshot()
        identity=hashlib.sha256(json.dumps(before,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        self.assertEqual(identity,os.environ['STRATA_BENCH_REAL_PACK_SHA256'])
        vocab=json.loads((folder/'vocab.json').read_text())
        tokens=[None]*len(vocab)
        for text,index in vocab.items():
            tokens[index]=text
        tok=ST.Tokenizer(tokens,(folder/'merges.txt').read_text().split('\n'),
                         json.loads((folder/'token_type.json').read_text()))
        engine=MockEngine(tok,'ok',max_context=262144)
        service=Service(engine,tok,ChatTemplate(folder/'chat_template.jinja'))
        service.host_names=host_names_for('127.0.0.1',service.allowed_hosts,service.trusted_origins)
        httpd=Server(('127.0.0.1',0),make_handler(service))
        worker=threading.Thread(target=lambda:httpd.serve_forever(poll_interval=.01),daemon=True)
        worker.start()
        base=f'http://127.0.0.1:{httpd.server_address[1]}'
        try:
            with patch.object(engine,'generate',side_effect=AssertionError('count-only test must never infer')):
                for index,target in enumerate([73729,73730,81921,81922,253919]):
                    suite=bench.Suite(base,'',262144,1,True,log=lambda _:None,prefill_only=True,
                        prefill_exact_tokens=target,workload_id='real-pack-exact')
                    messages,proof=bench.prefill_scaling.exact_prompt(suite,index,
                        lambda messages,timeout:bench.count_chat_tokens(base,'',messages,timeout))
                    body=bench.chat_body(messages,24,True)
                    normalized,tools,kwargs=openai_to_messages(service.with_shared(body,'openai'))
                    ids=service.encode_prompt(normalized,tools,kwargs,store=False)
                    self.assertEqual(len(ids),target)
                    self.assertLessEqual(proof['count_requests'],32)
                    print('EXACT_REAL_PACK '+json.dumps(dict(target_input_tokens=target,
                        rendered_input_tokens=len(ids),count_requests=proof['count_requests'],
                        construction_seconds=proof['construction_seconds'],
                        body_sha256=hashlib.sha256(json.dumps(body).encode()).hexdigest(),
                        token_ids_sha256=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),
                        native_engine_executed=False,physical_engine_rows_qualified=False)),flush=True)
                self.check_continuation_body(base, service, openai_to_messages)
        finally:
            httpd.shutdown();httpd.server_close();worker.join(3)
        self.assertFalse(worker.is_alive())
        self.assertEqual(snapshot(),before)


if __name__ == "__main__":
    unittest.main()
