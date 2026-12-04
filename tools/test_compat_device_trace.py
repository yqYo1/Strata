"""Host controls for the device-only compatibility graph trace."""

import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).parent / 'sycl'))
import compat_device_trace as device


class CompatDeviceTraceTests(unittest.TestCase):
    def setUp(self):
        self.receipt = dict(clock_domain=device.CLOCK, pti_revision=device.PTI_REVISION,
                            unitrace_system_time='1', native_exit_code=0, ownership_closed=True,
                            boot_unchanged=True, fresh_faults=[], native_execution_complete=True,
                            numerical_and_guard_check_passed=True,
                            clock_bounds={'phases': {phase: {'raw_ns': tick * 1000}
                                for phase, tick in zip(device.PHASES, (1, 2, 5, 26, 35), strict=True)}})
        self.events = [dict(ph='M', name='process_name', pid=7,
                            args={'name': 'DEVICE<Arc B570 [e20b] 0:5:0:0 #0>'})]
        copy_name = f'zeCommandListAppendMemoryCopy [{device.COPY_BYTES}]'
        for start, name in [(3, copy_name)]+[(start+step, name)
                for start in (6, 12, 18, 27)
                for step, name in enumerate((device.PRODUCE, device.CONSUME, copy_name), 0)]:
            self.events.append(dict(ph='X', cat='gpu_op', pid=7, ts=start, dur=1,
                                    name=name, args={'id': str(len(self.events))}))

    def test_complete_device_only_inventory(self):
        result = device.summarize(list(reversed(self.events)), self.receipt)
        self.assertEqual((result['kernels'], result['copies'], result['unique_replay_and_copy_instances']), (8, 5, 13))
        self.assertFalse(result['model_coverage_qualified'])
        self.assertFalse(result['observer_overhead_qualified'])

    def test_barrier_is_neither_a_replay_kernel_nor_a_copy(self):
        self.events.append(dict(ph='X', cat='gpu_op', name='zeCommandListAppendBarrier',
                                pid=7, ts=4, dur=1, args={'id': '20'}))
        result = device.summarize(self.events, self.receipt)
        self.assertEqual((result['kernels'], result['copies'], result['device_barriers']), (8, 5, 1))

    def test_duplicate_instance_fails_even_between_replays(self):
        self.events[-1]['args']['id'] = self.events[1]['args']['id']
        with self.assertRaisesRegex(ValueError, 'duplicate device instance'):
            device.summarize(self.events, self.receipt)

    def test_crossed_gate_fails_at_the_same_counts(self):
        self.events[-4].update(ts=25, dur=2)
        with self.assertRaisesRegex(ValueError, 'crosses a drained gate'):
            device.summarize(self.events, self.receipt)

    def test_reordered_pair_fails_at_the_same_counts(self):
        self.events[2]['name'], self.events[3]['name'] = self.events[3]['name'], self.events[2]['name']
        with self.assertRaisesRegex(ValueError, 'unexpected replay operation order'):
            device.summarize(self.events, self.receipt)

    def test_refuses_host_calls_or_a_foreign_device(self):
        foreign = copy.deepcopy(self.events)
        foreign[0]['args']['name'] = 'DEVICE<Arc B570 [e20b] 0:6:0:0 #0>'
        with self.assertRaisesRegex(ValueError, 'unexpected trace device'):
            device.summarize(foreign, self.receipt)
        self.events.append(dict(ph='X', cat='cpu_op'))
        with self.assertRaisesRegex(ValueError, 'host call logging is active'):
            device.summarize(self.events, self.receipt)

    def test_producer_filter_keeps_four_replays_and_all_readbacks(self):
        subset = [e for e in self.events if e['name'] != device.CONSUME]
        result = device.summarize(subset, self.receipt, included_kernel=device.PRODUCE)
        self.assertEqual((result['kernels'], result['copies'], result['unique_replay_and_copy_instances']), (4, 5, 9))
        self.assertEqual(result['included_kernel'], device.PRODUCE)
        self.assertFalse(result['model_coverage_qualified'])

    def test_filtered_trace_requires_exact_replays_and_copies(self):
        with self.assertRaisesRegex(ValueError, 'unexpected replay operation order or count'):
            device.summarize(self.events, self.receipt, included_kernel=device.PRODUCE)
        subset = [e for e in self.events[:-1] if e['name'] != device.CONSUME]
        with self.assertRaisesRegex(ValueError, 'unexpected replay operation order or count'):
            device.summarize(subset, self.receipt, included_kernel=device.PRODUCE)
