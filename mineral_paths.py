"""Local code always wins. External datasets and checkpoints are opt-in."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("EVOLUTION_DATA", ROOT / ".local-data")).expanduser().resolve()
for name in ("rl_latch16", "rl_multi5", "vla_rft", "vla_4task"):
    sys.path.insert(0, str(ROOT / ("mineral_v3_" + name)))
