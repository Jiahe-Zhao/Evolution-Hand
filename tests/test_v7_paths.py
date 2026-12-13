"""No CUDA required for path regression checks."""
from pathlib import Path
import unittest
import subprocess
import os
import sys

ROOT = Path(__file__).resolve().parents[1]

class PortableV7(unittest.TestCase):
    def test_no_host_paths(self):
        for pattern in ("mineral*/*.py", "mineral*/*.sh", "scripts/hand_vnext/**/*.py", "scripts/nov20/**/*.py"):
            for path in ROOT.glob(pattern):
                self.assertNotIn("/home/" + "zjh/", path.read_text(), str(path))

    def test_configured_data(self):
        env = dict(os.environ, EVOLUTION_DATA=str(ROOT / "data elsewhere"))
        subprocess.run([sys.executable, "-c",
            "import mineral_paths as p; assert p.DATA == p.ROOT / 'data elsewhere'"],
            cwd=ROOT, env=env, check=True)

    def test_objects(self):
        for name in ("09", "15", "19", "22"):
            self.assertTrue((ROOT / "assets/ax50_scene_objects" / (name + ".xml")).is_file())
        self.assertTrue((ROOT / "mineral_v3_rl_multi5/keys17_object.xml").is_file())
