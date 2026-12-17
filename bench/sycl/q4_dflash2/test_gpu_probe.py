import unittest

from gpu_probe import FIELDS, LEAN, NS, parse, summarize


class Progress(unittest.TestCase):
    def test_attached_records(self):
        from natural import split_progress
        for prefix in ("thinking: 409 of budget 18432 (max 24576)", "answering: 8329 of max 24576"):
            status = "[strata] " + prefix + " tokens, 46.6 tok/s, 29 s"
            for record in ("Q4 swap 10 115 34 627 1769472", "Q4 swaps 1", "Q4 routes 0 1 0032"):
                self.assertEqual(split_progress(status + record), status + "\n" + record)
                self.assertEqual(split_progress("unknown" + record), "unknown" + record)
                self.assertEqual(split_progress(record), record)


class Residency(unittest.TestCase):
    def test_publication_coverage(self):
        from gpu_probe import check_publications
        row = "Q4 residency checked entries=10240 occupied=2244\n"
        start = "Q4 prefill calls=1 begin=0 count=1027 route=ordinary\n"
        good = row * 2 + start + row * 67
        check_publications(good, True)
        check_publications("", False)
        for broken in (good.replace("2244", "2243", 1), row * 3 + start + row * 66,
                       good + row * 2, good.replace(start, "")):
            with self.assertRaises(RuntimeError):
                check_publications(broken, True)
        with self.assertRaises(RuntimeError):
            check_publications(good, False)


class Telemetry(unittest.TestCase):
    def setUp(self):
        self.lines = [",".join(["Timestamp", "DeviceId", *[x + " (%)" for x in FIELDS]])]
        for t in range(20):
            stamp = f"23:59:{50+t}.500" if t < 10 else f"00:00:{t-10:02}.500"
            self.lines.append(",".join([stamp, "0", "N/A", str(t), *(["0"] * (len(FIELDS)-2))]))

    def parsed(self, lines):
        return parse("\n".join(lines), 0, 20*NS, 86390*NS, 20)

    def test_midnight_and_transition_exclusion(self):
        labels, values = self.parsed(self.lines)
        size, result = summarize(labels, values, 0, 20 * NS)
        self.assertEqual(size, 17)
        self.assertIsNone(result[labels[0]])
        self.assertEqual(result[labels[1]], [17, 2, 10, 18])
        self.assertEqual(result[labels[2]], [17, 0, 0, 0])
        self.assertIsNone(result["temperature.gpu (%)"])

    def test_missing_or_corrupt_sampling(self):
        for bad in (self.lines[:-1], self.lines[:5]+[self.lines[4]]+self.lines[6:]):
            with self.assertRaises(RuntimeError):
                self.parsed(bad)
        for item in ("nan", "-1", "101"):
            with self.assertRaises(RuntimeError):
                self.parsed([x.replace("N/A", item) for x in self.lines])

    def test_short_phase(self):
        labels, values = self.parsed(self.lines)
        with self.assertRaises(RuntimeError):
            summarize(labels, values, 0, 8*NS)

    def test_clock_reasons(self):
        from gpu_probe import REASON
        lines = ["Timestamp,DeviceId," + REASON]
        for i, row in enumerate(self.lines[1:]):
            lines.append(row.split(",")[0] + ",0," + ("N/A" if i == 2 else "Power" if i == 5 else "None"))
        labels, values = parse("\n".join(lines), 0, 20*NS, 86390*NS, 20, [REASON])
        size, result = summarize(labels, values, 0, 20*NS)
        self.assertEqual(size, 17)
        self.assertEqual(result[REASON], {"Power": 1, "None": 15})
        with self.assertRaises(RuntimeError):
            parse("\n".join(lines).replace("Power", ""), 0, 20*NS, 86390*NS, 20, [REASON])

    def test_lean(self):
        cols = [0, 1] + [2 + FIELDS.index(name) for name in LEAN]
        lines = [",".join(line.split(",")[i] for i in cols) for line in self.lines]
        labels, values = parse("\n".join(lines), 0, 20*NS, 86390*NS, 20, LEAN)
        self.assertEqual(len(labels), 6)
        self.assertEqual(len(values[0][1]), 6)
        with self.assertRaises(RuntimeError):
            self.parsed(lines)

    def test_window_time(self):
        from gpu_probe import timing_rows
        line = ("strata decode timing: 271 windows, avg T 7.41, 7.19 tokens/window, 90.00 ms/window = "
                "verify 84.00 (GPU-reach wait 10.00 + per-layer host 44.00 [plan 1.00 actq 1.00 jobs "
                "1.00 CPU 41.00] + stage 1.00) + commit/emit 1.00 + draft 5.00; per layer-window: "
                "CPU experts 1.00 (1.00 entries), VRAM hits 4.00, PCIe 0.00")
        row = dict(drafts_offered=1737, generated_tokens=1949, decode_ms=24390)
        self.assertEqual(timing_rows(line, row), (84, 10, 44, 41, 1, 5))
        for bad in ("CPU 88.00", "CPU nan", "cpu 41.00"):
            with self.assertRaises(RuntimeError):
                timing_rows(line.replace("CPU 41.00", bad), row)

        gap = line.replace("verify 84.00", "verify 77.00")
        with self.assertRaises(RuntimeError):
            timing_rows(gap, row)
        self.assertEqual(timing_rows(gap, row, sensitivity=True)[:2], (7, 7/90))
        with self.assertRaises(RuntimeError):
            timing_rows(line.replace("verify 84.00", "verify 89.00"), row, sensitivity=True)

    def test_exchange_clocks(self):
        from gpu_probe import exchange_clocks
        warm = "".join(f"strata decode timing: {n} windows, test\nQ4 decode exchange test\n"
                       for n in (4, 1, 1, 3))
        line = warm + ("strata decode timing: 271 windows, test\nQ4 decode exchange slots=500 "
                "apply=271,271000000,500,0 wait=67,270000000,400,0 publish=67,90,20,0 "
                "upload=67,900,80,0 join=68,271000000,20,0 worker=68,3000000000,600,0")
        self.assertEqual(exchange_clocks(line, 2.5, 90), (500, .5))
        for old, bad in (("upload=67", "upload=65"), ("500,0", "500,1"),
                         ("wait=67,27", "wait=67,37"), ("join=68", "join=67"),
                         ("slots=500", "slots=9000"), ("4 windows", "3 windows")):
            with self.assertRaises(RuntimeError):
                exchange_clocks(line.replace(old, bad), 2.5, 90)
        with self.assertRaises(RuntimeError):
            exchange_clocks(line.replace("slots=500", "slots=4289"), 2.5, 90, cap=64)
        for gap in (1, 12):
            with self.assertRaises(RuntimeError):
                exchange_clocks(line, gap, 90)

    def test_journal_replacement_during_budget_scan(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from screen import budget
        with TemporaryDirectory() as folder:
            root = Path(folder)
            tmp = root / "journal-state.tmp"
            tmp.write_text("ready")
            tmp.replace(root / "journal-state.json")
            with patch.object(Path, "rglob", return_value=[tmp]):
                budget(root, 0)
            with patch.object(Path, "rglob", return_value=[root / "missing.log"]):
                with self.assertRaises(FileNotFoundError):
                    budget(root, 0)
            (root / "session").mkdir()
            (root / "session" / "data").write_bytes(b"x")
            with self.assertRaises(RuntimeError):
                budget(root, 0)
