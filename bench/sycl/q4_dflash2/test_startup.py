"""Startup evidence comes from the effective native command and loaded drafter."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools/sycl"))
from qwen4_arc_bench import check_dflash2_boot
from qwen4_dflash2 import PACKS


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


if __name__ == "__main__":
    unittest.main()
