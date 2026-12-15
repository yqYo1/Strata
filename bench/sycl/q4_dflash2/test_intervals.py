"""Check exact input coverage independently of the GPU timing parser."""
from types import SimpleNamespace
import unittest

from intervals import (BOUNDARIES, CASES, DETAIL, GDN, check_cnr, check_expansions, detail_receipt, input_receipt,
                       ledger_receipt, match_ledger, match_projections, projection_receipt,
                       handoff_work, projection_window, schedule)


SUFFIXES = [f"{x:04x}" for x in range(30)]
STATE = "strata prefill: GDN_HASH " + " ".join(SUFFIXES) + " \n"
FULL = "Q4 prefill ids mode=3 first=0 rows=40960 chunks=20 verified\n"
LAST = "Q4 prefill ids mode=3 first=40960 rows=33184 chunks=17 verified\n"


class InputReceipt(unittest.TestCase):
    def test_handoff_scope(self):
        cfg = dict(gdn_handoff=True, case="32k", cnr=False, focus=False, verify_ids=False,
                   ledger=None, project=0, reuse=0, fence=0, gdn=0, count_pair=False)
        self.assertEqual(schedule(SimpleNamespace(**cfg)), ((1, 0),) * 3)
        for field in cfg.keys() - {"gdn_handoff"}:
            self.assertRaises(RuntimeError, schedule, SimpleNamespace(**(cfg | {field: 1})))

    def test_handoff_work(self):
        def trace(route, rows=10, expert=1):
            return [dict(detail=[{"l": 0, route: rows, "input": 0}], experts=[expert], rows=rows)]
        ref = trace("pipe")
        self.assertEqual(handoff_work(ref), handoff_work(trace("paired")))
        self.assertEqual(ref, trace("pipe"))
        self.assertNotEqual(handoff_work(ref), handoff_work(trace("reg", expert=2)))
        self.assertNotEqual(handoff_work(ref), handoff_work(trace("pipe", rows=11)))

    def read(self, log, mode=3):
        return input_receipt(log, mode, 74144, 40960, 2048)

    def test_complete(self):
        for m in (2, 3):
            self.assertEqual(self.read((FULL + LAST + STATE).replace("mode=3", f"mode={m}"), m), SUFFIXES)
        for m in (0, 1):
            self.assertEqual(self.read(STATE, m), SUFFIXES)

    def test_partial_or_wrong_route(self):
        for log in (FULL, LAST, LAST + FULL, FULL * 2, FULL + LAST * 2, FULL + LAST.replace("17", "16"),
                    FULL + LAST.replace("33184", "32768"), FULL + LAST.replace("40960", "40959")):
            with self.subTest(log=log), self.assertRaises(RuntimeError):
                self.read(log + STATE)
        for m in (0, 1, 2):
            with self.assertRaises(RuntimeError):
                self.read(FULL + LAST + STATE, m)

    def test_bad_state(self):
        for state in ("", STATE * 2, STATE.replace("0000", ""), STATE.replace("001d", "ffx0")):
            with self.subTest(state=state), self.assertRaises(RuntimeError):
                self.read(FULL + LAST + state)


class DetailTests(unittest.TestCase):
    def test_gdn_detail(self):
        body = dict.fromkeys(DETAIL, 1)
        body.update(dict.fromkeys(GDN, 0))
        body["pipe"] = 4096
        line = "Q4SUB l=1 " + " ".join(f"{k}={v}" for k, v in body.items())
        self.assertEqual(detail_receipt(line, 1, 4096, 10, True, 0)["pipe"], 4096)
        for change in (line.replace("pipe=4096", "pipe=4095"), line.replace("reg=0", "reg=1"),
                       line.replace("input=1", "input=0"), line.replace("ple=1", "ple=2"), line + " pipe=4096"):
            with self.assertRaises(RuntimeError):
                detail_receipt(change, 1, 4096, 10, True, 0)
        with self.assertRaises(RuntimeError):
            detail_receipt(line, 1, 4096, 10, True, 1)

    def test_end_layer(self):
        body = dict.fromkeys((*DETAIL, *GDN), 0)
        body["input"] = 11
        line = "Q4SUB l=40 " + " ".join(f"{k}={v}" for k, v in body.items())
        detail_receipt(line, 40, 3, 12, True, 0)
        with self.assertRaises(RuntimeError):
            detail_receipt(line.replace("shared=0", "shared=1"), 40, 3, 12, True, 0)

    def test_projection_bounds(self):
        for n in (1, 7, 8, 15, 16, 17, 23, 24, 32):
            shape = dict(routes=["S1/1"], counts=[1] * (n - 1) + [8192])
            for fence, count, markers in ((0, n // 16, 0), (1, max(n // 8 - 1, 0), n // 8)):
                line = f"Q4WIN l=3 mode={fence} slices={n} drains={count} markers={markers}"
                self.assertEqual(projection_window(line, 3, fence, shape), (n, count, markers))
                with self.assertRaises(RuntimeError):
                    projection_window(line, 3, fence, dict(shape, counts=[8193] + shape["counts"][1:]))
                with self.assertRaises(RuntimeError):
                    projection_window(line, 3, fence, dict(shape, routes=["M1/1"]))


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.trace = [dict(sweep=dict(rows=8192), layers=[dict(copies=2)] * 40,
                           experts=[dict(counts=[1, 1, 2, 0])] * 40)]
        self.lines = "".join(f"Q4SUM l={i} rows=8192 direct=1 staged=1 resident=1 " +
                             " ".join(f"{key}={i:016x}" for key in BOUNDARIES) + "\n" for i in range(40))

    def test_ledger(self):
        values = ledger_receipt(self.lines, self.trace, 8192, True)
        match_ledger(values, values)
        self.assertEqual(ledger_receipt("", [], 0, False), [])
        for change in (self.lines * 2, self.lines[1:], self.lines.replace("l=7 ", "l=8 "),
                       self.lines.replace(" w=", " ids="), self.lines.replace(" x=", " x=0"),
                       self.lines.replace("direct=1", "direct=0"), self.lines.replace("resident=1", "resident=0")):
            with self.assertRaises(RuntimeError):
                ledger_receipt(change, self.trace, 8192, True)
        with self.assertRaises(RuntimeError):
            ledger_receipt(self.lines, self.trace, 8192, False)
        for name in BOUNDARIES:
            altered = values.copy()
            altered[7] = dict(altered[7], **{name: "1" * 16})
            with self.assertRaisesRegex(RuntimeError, "layer.*7.*" + name):
                match_ledger(values, altered)

    def test_first_layer_major_request(self):
        self.assertEqual(CASES["edge"][1] - 1, 4096 + 1)
        for context, count, _ in CASES.values():
            self.assertGreater(count - 1, 2048 if context == 1048576 else 4096)

    def test_schedule(self):
        a = SimpleNamespace(verify_ids=False, focus=False, ledger="reverse", case="small", fence=0, gdn=0)
        self.assertEqual(schedule(a), ((1, 2), (1, 0), (3, 0), (2, 0)))
        a.case = "32k"
        with self.assertRaises(RuntimeError):
            schedule(a)
        a.ledger = None
        a.focus = True
        self.assertEqual(schedule(a), ((0, 0), (1, 0), (3, 0), (0, 0)))
        a.verify_ids = True
        with self.assertRaises(RuntimeError):
            schedule(a)

    def test_focus(self):
        tokens = dict.fromkeys((*DETAIL, *GDN), 0)
        tokens.update(gd_rec=4, pipe=8192)
        line = "Q4SUB l=8 " + " ".join(f"{k}={v}" for k, v in tokens.items())
        detail_receipt(line, 8, 8192, 5, True, 0, True)
        for change in (line.replace("gd_rec=4", "gd_rec=0"), line.replace("input=0", "input=1")):
            with self.assertRaises(RuntimeError):
                detail_receipt(change, 8, 8192, 5, True, 0, True)

    def test_split_reuse(self):
        shapes = [dict(counts=[0, 8192, 8193, 16384, 16385, 1])]
        lines = ["Q4REUSE l=0 expanded=5 kept=4"]
        check_expansions(lines, shapes, True)
        check_expansions([], shapes, False)
        for data, mode in ((lines, False), ([], True), (lines * 2, True),
                           ([lines[0].replace("kept=4", "kept=3")], True)):
            with self.assertRaises(RuntimeError):
                check_expansions(data, shapes, mode)


class ProjectionChecks(unittest.TestCase):
    def setUp(self):
        self.shape = [dict(counts=[1] * 8 + [0] * 248)]
        self.ledger = [dict(resident=0, direct=8, staged=0)]
        self.lines = [f"Q4PROJ 0 {i} {i} 1 0" + " 1122334455667788" * 7 for i in range(8)]
        self.lines.append("Q4PROJ_OK 8 9177600 64 0")

    def read(self, lines, mode=1):
        return projection_receipt("\n".join(lines), self.shape, self.ledger, 1, mode)

    def test_coverage(self):
        ref = self.read(self.lines)
        self.assertEqual(len(ref), 8)
        self.assertEqual(self.read([], 0), [])
        serial = self.lines[:-1] + [self.lines[-1][:-1] + "8"]
        match_projections(ref, self.read(serial, 2))
        self.assertRaises(RuntimeError, self.read, serial, 1)
        self.assertRaises(RuntimeError, self.read, self.lines, 2)
        for data in (self.lines[:-1], self.lines[1:], self.lines[::-1], self.lines * 2):
            self.assertRaises(RuntimeError, self.read, data)
        self.assertRaises(RuntimeError, self.read, self.lines, 0)

    def test_invalid_component(self):
        ref = self.read(self.lines)
        for new in ("Q4PROJ 0 1 1 1 1", "Q4PROJ 0 1 0 1 0", "Q4PROJ 0 1 1 1 0 x"):
            lines = self.lines.copy()
            lines[1] = lines[1].replace("Q4PROJ 0 1 1 1 0", new)
            self.assertRaises(RuntimeError, self.read, lines)
        lines = self.lines.copy()
        lines[2] = lines[2][:-1] + "f"
        with self.assertRaisesRegex(RuntimeError, "down"):
            match_projections(ref, self.read(lines))
        self.assertRaises(RuntimeError, match_projections, ref, ref[:-1])

    def test_schedule(self):
        cfg = dict(ledger="forward", project=1, focus=False, verify_ids=False,
                   reuse=0, gdn=0, case="edge", fence=0)
        self.assertEqual(schedule(SimpleNamespace(**cfg)), ((1, 2), (1, 0)))
        for bad in (dict(focus=True), dict(ledger="reverse"), dict(case="32k"),
                    dict(ledger=None), dict(gdn=1), dict(reuse=1), dict(fence=1)):
            self.assertRaises(RuntimeError, schedule, SimpleNamespace(**(cfg | bad)))


class CountPairTests(unittest.TestCase):
    def test_pair_scope(self):
        cfg = dict(case="edge", ledger=None, focus=False, verify_ids=False, gdn=0,
                   reuse=0, project=0, fence=0, count_pair=True, cnr=False)
        for case in ("edge", "small"):
            for ledger in (None, "forward"):
                for cnr in (False, True):
                    args = SimpleNamespace(**(cfg | dict(ledger=ledger, case=case, cnr=cnr)))
                    self.assertEqual(schedule(args), ((1, 2), (1, 0)))
        for bad in (dict(cnr=True, count_pair=False), dict(project=1, ledger="forward"),
                    dict(case="32k"), dict(focus=True), dict(gdn=1), dict(verify_ids=True),
                    dict(ledger="reverse"), dict(fence=1), dict(reuse=1)):
            self.assertRaises(RuntimeError, schedule, SimpleNamespace(**(cfg | bad)))

    def test_environment(self):
        check_cnr({b"XYZ=AUTO"}, False)
        check_cnr({b"MKL_CBWR=AUTO", b"XYZ=1"}, True)
        for env, cnr in ((set(), True), ({b"MKL_CBWR="}, False), ({b"MKL_CBWR=AUTO"}, False),
                         ({b"MKL_CBWR=AVX2"}, True), ({b"MKL_CBWR=AUTO", b"MKL_CBWR=OFF"}, True)):
            self.assertRaises(RuntimeError, check_cnr, env, cnr)


if __name__ == "__main__":
    unittest.main()
