"""Startup evidence comes from the effective native command and loaded drafter."""
from pathlib import Path
import json
import tempfile
from unittest import mock
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools/sycl"))
from qwen4_arc_bench import check_dflash2_boot
from qwen4_dflash2 import PACKS
import qwen4_arc as launch


class AssetChecks(unittest.TestCase):
    def test_full_hash_and_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            packed = parent / "strata-v0229"
            (packed / "pack/tokenizer").mkdir(parents=True)
            for item in (*launch.PREPARED, "pack/extra.bin"):
                (packed / item).write_bytes(item.encode())
            path = packed / "ready.json"
            ready = {"recipe": "r", "sha256": launch.prepared_hashes(packed)}
            path.write_text(json.dumps(ready))
            paths = parent / "first", parent / "second"
            for f in paths:
                f.write_bytes(f.name.encode())
            shards = [(p.name, p.stat().st_size, launch.sha(p)) for p in paths]
            with mock.patch.dict(launch.SHARDS, test=tuple(shards)):
                for parallel in (False, True):
                    def verify():
                        return launch.check_launch_assets(parent, "test", "r", parallel=parallel)
                    self.assertEqual(verify(), paths)
                    for f in (*paths, *(packed / p for p in ready["sha256"])):
                        data = f.read_bytes()
                        f.write_bytes(b"x" * len(data))
                        with self.assertRaises(ValueError):
                            verify()
                        f.write_bytes(data)
                    extra = packed / "pack/unknown"
                    extra.touch()
                    with self.assertRaises(ValueError):
                        verify()
                    extra.unlink()
                    with self.assertRaises(ValueError):
                        launch.check_launch_assets(parent, "test", "wrong", parallel=parallel)
                    self.assertEqual(verify(), paths)


class Startup(unittest.TestCase):
    def log(self, selector="bf16"):
        rows = "bf16" if selector == "bf16" else "Q4_0"
        return (f"[strata] engine started: strata --serve --draft dflash2 --draft-model /pack/{PACKS[selector][0]} "
                "--draft-tap block-input --draft-fallback none --draft-conf 0.6 --draft-cap 8 --spec 8\n"
                f"248320-token draft head (515.3 MiB), selector codebooks: {rows} rows\n"
                "DFlash2 drafter on (graphs captured in 55 ms); windows up to 8 tokens; no MTP layer is loaded\n")

    def test_spec_at_end_or_middle(self):
        for kind in ("bf16", "q4"):
            boot = self.log(kind)
            check_dflash2_boot(boot, kind, 0.6, 8)
            check_dflash2_boot(boot.replace("--spec 8", "--spec 8 --port 18084"), kind, 0.6, 8)

    def test_malformed_or_wrong_mode(self):
        boot = self.log()
        for changed in ("", "--spec", "--spec 80", "--spec 8 --spec 8", "--spec 8 --mtp"):
            with self.subTest(changed=changed), self.assertRaises(RuntimeError):
                check_dflash2_boot(boot.replace("--spec 8", changed), "bf16", 0.6, 8)
        for log in (boot + boot, boot.replace("bf16 rows", "Q4_0 rows"), boot + "mtp: draft layer loaded",
                    boot.replace("--draft-conf 0.6", "--draft-conf 0.7"),
                    boot.replace("--draft-cap 8", "--draft-cap 4"), self.log("q4")):
            with self.assertRaises(RuntimeError):
                check_dflash2_boot(log, "bf16", 0.6, 8)


class PrefillDispatch(unittest.TestCase):
    def test_actual_score_and_selection_boundaries(self):
        from intervals import counters
        for reach in (2047, 2048, 4607, 4608):
            sweep = dict(first=4 * (reach - 1) - 256, rows=256)
            for context in (65536, 262144, 1048576):
                x = counters(sweep, 2048, context)
                self.assertEqual((x["pairs"], x["reach"]), (256 * reach, reach))
                self.assertEqual(x["tile"], 4259 if reach >= 2048 else 0)
                self.assertEqual(x["calls"], 0 if reach < 2048 else 1 + int(reach > 4259))
                route = "reg33" if context == 65536 else "wide" if reach >= 4608 else "ref"
                self.assertEqual(x[route], 256)
                self.assertEqual(x["reg33"] + x["wide"] + x["ref"], 256)
        residue = counters(dict(first=40960, rows=2050), 2048, 262144)
        self.assertEqual((residue["q"], residue["attn"], residue["batches"]), (2050, 2, 9))

    def test_member_and_row_caps(self):
        from intervals import expert_shape
        fmt = (12, 12, 1769472)
        transfers = dict(copies=2, h2d=2 * fmt[2])
        header = "Q4EX l=9 n=2048 ff=512 k=8 gu=12 down=12 cap=8192 members=16 had_gu=0 had_down=0 tail=0 "
        cases = [(8192, [256] * 256, ["N16/4096"] * 16),
                 (8193, [8193] * 8 + [0] * 248, ["B1/8192", "B1/1"] * 8)]
        for width, counts, groups in cases:
            record = header + "m=" + ",".join(map(str, counts)) + " groups=" + ",".join(groups)
            parsed = expert_shape(record, 9, width, fmt, transfers)
            self.assertEqual((parsed["counts"], parsed["routes"]), (counts, groups))
            for invalid in (record.rsplit(",", 1)[0], record + ",S1/1",
                            record.replace(groups[0], "U1/1", 1), record.replace("gu=12", "gu=8"),
                            record.replace(groups[0], "N1/4096", 1)):
                with self.assertRaises(RuntimeError):
                    expert_shape(invalid, 9, width, fmt, transfers)
            with self.assertRaises(RuntimeError):
                expert_shape(record, 9, width, fmt, dict(copies=2, h2d=fmt[2]))
            with self.assertRaises(RuntimeError):
                expert_shape(record, 9, width + 1, fmt, transfers)


if __name__ == "__main__":
    unittest.main()
