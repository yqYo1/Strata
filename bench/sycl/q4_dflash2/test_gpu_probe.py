import unittest

from gpu_probe import FIELDS, LEAN, NS, parse, summarize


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
