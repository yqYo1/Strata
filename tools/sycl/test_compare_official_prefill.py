"""Check capture of native stderr at a paused prefill request boundary."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import compare_official_prefill as comparison


COPY = b'strata serve: SYCL_EXPERT_COPY submitted_blobs=0\n'


class RequestLogCapture(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'engine.stderr'

    def test_waits_for_complete_footer_of_current_request(self):
        self.path.write_bytes(COPY + b'prefill\n' + COPY[:-1])

        def finish_footer(_interval):
            with self.path.open('ab') as stream:
                stream.write(b'\n')

        with patch.object(comparison.time, 'sleep', side_effect=finish_footer) as sleep:
            raw = comparison.read_request_log(self.path, len(COPY), wait_for_copy=True)
        sleep.assert_called_once()
        self.assertEqual(raw, b'prefill\n' + COPY)

    def test_missing_footer_fails_even_with_a_previous_request(self):
        self.path.write_bytes(COPY + b'prefill\n')
        with patch.object(comparison.time, 'monotonic', side_effect=[0, 5]):
            with self.assertRaisesRegex(RuntimeError, 'expert-copy footer deadline'):
                comparison.read_request_log(self.path, len(COPY), wait_for_copy=True)

    def test_legacy_log_uses_current_snapshot(self):
        self.path.write_bytes(b'legacy warmup\nprefill\n')
        raw = comparison.read_request_log(self.path, len(b'legacy warmup\n'), wait_for_copy=False)
        self.assertEqual(raw, b'prefill\n')


if __name__ == '__main__':
    unittest.main()
