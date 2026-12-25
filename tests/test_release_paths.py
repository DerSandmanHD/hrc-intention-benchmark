import json
from pathlib import Path, PureWindowsPath
import unittest


class ReleasePaths(unittest.TestCase):
    def test_portable_checkpoint_inventory(self):
        root = Path(__file__).resolve().parents[1] / "weights"
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        paths = [item["path"] for item in manifest["checkpoints"]]
        self.assertEqual(len(paths), len(set(paths)))
        self.assertEqual(sorted(paths), sorted(
            PureWindowsPath(p.relative_to(root)).as_posix() for p in root.rglob("*.pt")
        ))
