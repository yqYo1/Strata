"""Check both startup paths on a miniature sharded model and pack."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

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


if __name__ == "__main__":
    unittest.main()
