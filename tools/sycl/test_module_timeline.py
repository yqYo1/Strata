import unittest

import module_timeline


class ModuleTimelineTests(unittest.TestCase):
    def test_partition_preserves_supplied_families_and_empty_regions(self):
        spans = {'qsa_prefix': [(6, 11), (20, 28), (24, 29), (39, 43)],
                 'unused': []}
        result = module_timeline.partition(spans, 0, 60, [(15, 40, 2), (45, 55, 1)])

        self.assertEqual(result['startup']['qsa_prefix'],
                         dict(calls=1, service_ns=5, interval_union_ns=5))
        self.assertEqual(result['request_0']['qsa_prefix'],
                         dict(calls=2, service_ns=13, interval_union_ns=9))
        self.assertEqual(result['boundary_uncertain']['qsa_prefix'],
                         dict(calls=1, service_ns=4, interval_union_ns=4))
        empty = dict(calls=0, service_ns=0, interval_union_ns=0)
        self.assertEqual(result['request_1']['qsa_prefix'], empty)
        self.assertTrue(all(region['unused'] == empty for region in result.values()))


if __name__ == '__main__':
    unittest.main()
