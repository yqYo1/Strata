from collections import Counter
import itertools
import unittest

from sycl import dflash2_prefill_rank_replay as rank


class DecodeRankReplayTest(unittest.TestCase):
    def test_counts_grouped_jobs_and_rows_at_output_boundaries(self):
        route = rank.replay.ROUTE
        layers = rank.replay.LAYERS
        first_row = range(10)
        second_row = range(5, 15)
        windows = ((first_row, second_row), (first_row,), (first_row, second_row))
        data = b''.join(route.pack(layer, 10, *row, bytes(40))
                        for window in windows for layer in range(layers) for row in window)

        counts = rank.replay_segments(data, (2, 1, 2), (31, 32, 128))

        self.assertEqual(counts[0][0][7, 2], 1)
        self.assertEqual(counts[1][0][7, 1], 1)
        self.assertEqual(counts[2][0][7, 2], 1)
        self.assertEqual(counts[0][0][0, 1], 1)
        self.assertTrue(all(not layer for segment in counts[3:] for layer in segment))

        # Keep expert 7 on the GPU. The other specialists contribute 37 jobs
        # over 45 routed rows per layer, including grouped width-two calls.
        size = 1_510_400
        work = rank.replay.score(rank.combined_counts(counts), [1 << 7] * layers,
                                 [(22, 20, size)] * layers)
        self.assertEqual(work['jobs_NT'], [29 * layers, 8 * layers, 0, 0])
        self.assertEqual(work['cpu_jobs'], 37 * layers)
        self.assertEqual(work['cpu_entries'], 45 * layers)
        self.assertEqual(work['logical_job_blob_bytes'], 37 * layers * size)

    def test_relaxed_budget_never_excludes_an_affordable_placement(self):
        proposals = [(9, 5), (8, 4), (5, 4), (2, 1)]
        for swaps in range(len(proposals) + 1):
            for nbytes in range(15):
                exact = max(sum(gain for gain, _ in chosen)
                            for n in range(swaps + 1) for chosen in itertools.combinations(proposals, n)
                            if sum(size for _, size in chosen) <= nbytes)
                with self.subTest(swaps=swaps, nbytes=nbytes):
                    self.assertGreaterEqual(rank.relaxed_swap_bound(proposals, swaps, nbytes), exact)

    def test_added_residency_keeps_stock_and_prices_grouped_cpu_work(self):
        route = [Counter({(0, 1): 4, (1, 2): 2, (2, 4): 100}), Counter({(7, 1): 3})]
        stock = [1 << 2, 0]
        formats = [(22, 20, 1023), (21, 20, 2048)]
        costs = {(22, 20, 1): 10, (22, 20, 2): 15, (21, 20, 1): 15}

        for required, expected in ((0, 0), (40, 1024), (50, 1366), (116, None)):
            with self.subTest(required=required):
                self.assertEqual(rank.added_residency_floor(route, stock, formats, costs, required), expected)

    def test_capture_memory_uses_decode_phase_and_width(self):
        frame = ("strata verify: phase=prompt tokens=1 q6_reference_calls=21 q6_columns_calls=82\n"
                 "strata verify: capture 1 tokens 21.751 ms, free VRAM 292.8 MiB\n"
                 "strata verify: phase=decode tokens=1 q6_reference_calls=21 q6_columns_calls=82\n"
                 "strata verify: capture 1 tokens 22.091 ms, free VRAM 158.9 MiB\n"
                 "strata verify: phase=decode tokens=1 q6_reference_calls=21 q6_columns_calls=82\n"
                 "strata verify: capture 1 tokens 22.091 ms, free VRAM 158.8 MiB\n"
                 "strata verify: phase=decode tokens=4 q6_reference_calls=0 q6_columns_calls=0\n")
        self.assertEqual(rank.decode_capture_memory(frame), {
            '1': {'samples': 2, 'min_free_mib': 158.8, 'max_free_mib': 158.9},
        })
        with self.assertRaisesRegex(ValueError, 'ambiguous decode capture ownership'):
            rank.decode_capture_memory(frame + 'strata verify: capture 2 tokens 22.091 ms, free VRAM 158.9 MiB\n')
