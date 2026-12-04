"""Host controls for attribution from an owned device-only timeline."""

import unittest

from dflash2_device_window import reduce_window


class DeviceWindowTests(unittest.TestCase):
    windows = dict(capture_begin=1000, capture_end=10000, begin=3000, end=8000)

    @staticmethod
    def label(pid, pci='0:5:0:0'):
        return dict(ph='M', name='process_name', pid=pid, args={'name': f'DEVICE<host>[Arc B570] {pci} #0'})

    @staticmethod
    def gpu(work_id, name, ts, dur, pid=35):
        return dict(ph='X', cat='gpu_op', pid=pid, name=name, ts=ts, dur=dur, args={'id': work_id})

    def trace(self):
        return [self.label(35),
                self.gpu('1', 'early_kernel', 1, 1),
                self.gpu('2', 'verify_op[SIMD32]', 3, 3),
                self.gpu('3', 'zeCommandListAppendMemoryCopy(M2D)[64]', 4, 1),
                self.gpu('4', 'zeCommandListAppendMemoryCopy(D2D)[128]', 7, 2)]

    def test_overlap_and_unprorated_crossing_payload(self):
        out = reduce_window(self.trace(), **self.windows)
        self.assertEqual(out['observed_GPU_union_ns'], 4000)
        self.assertEqual(out['observed_kernel_union_ns'], 3000)
        self.assertEqual(out['observed_copy_union_ns'], 2000)
        self.assertEqual(out['observed_copy_kernel_overlap_ns'], 1000)
        self.assertEqual(out['time_outside_observed_GPU_intervals_ns'], 1000)
        self.assertEqual(out['outside_window_events'], 1)
        self.assertEqual(out['boundary_crossing_events'], {'copy': 1})
        self.assertEqual(out['contained_requested_payload_bytes'], {'copy/M2D': 64})
        self.assertEqual(out['crossing_requested_payload_bytes'], {'copy/D2D': 128})
        kernel, = out['top_kernels']
        self.assertEqual((kernel['name'], kernel['calls'], kernel['clipped_service_ns']), ('verify_op', 1, 3000))
        self.assertRegex(kernel['name_sha256'], r'^[a-f0-9]{64}$')

    def test_duplicate_outside_and_inside_the_window_refused(self):
        events = self.trace()
        events[1]['args']['id'] = events[2]['args']['id']
        with self.assertRaisesRegex(ValueError, 'duplicate device instance'):
            reduce_window(events, **self.windows)

    def test_host_calls_and_foreign_lanes_refused(self):
        with self.assertRaisesRegex(ValueError, 'host callback output'):
            reduce_window(self.trace() + [{'ph': 'X', 'cat': 'cpu_op'}], **self.windows)
        lane = self.label(19, '0:7:0:0')
        event = self.gpu('5', 'foreign_op', 7, 1, pid=19)
        with self.assertRaisesRegex(ValueError, 'unexpected device event or PCI lane'):
            reduce_window(self.trace() + [lane, event], **self.windows)

    def test_event_after_owned_capture_refused(self):
        event = self.gpu('5', 'late_op', 9, 2)
        with self.assertRaisesRegex(ValueError, 'GPU event outside owned capture'):
            reduce_window(self.trace() + [event], **self.windows)
