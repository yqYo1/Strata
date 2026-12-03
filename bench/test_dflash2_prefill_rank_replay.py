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
