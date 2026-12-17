"""Recompute P3.7 and the P4.2 A/B/C tables outside the repository."""
import csv
import math
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1] / "results"
if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        for stage, command, files in [
            ("p37",["study.py"],["summary.csv"]),
            ("p42",["analysis.py"],["summary.csv"]),
            ("p42b",["confirm.py","full"],["combined.csv"]),
            ("p42c",["analyze.py"],["cases.csv"]),
        ]:
            src = root/stage
            dest = Path(work)/stage
            shutil.copytree(src,dest)
            for name in files:
                (dest/name).unlink()
            subprocess.run([sys.executable,*command],cwd=dest,env=dict(os.environ,OPENBLAS_NUM_THREADS="1"),check=True)
            for name in files:
                with (src/name).open() as a, (dest/name).open() as b:
                    for i,(x,y) in enumerate(zip(csv.reader(a),csv.reader(b),strict=True)):
                        for old,new in zip(x,y,strict=True):
                            if old != new and not math.isclose(float(old),float(new),rel_tol=1e-12,abs_tol=1e-12):
                                raise ValueError(f"table mismatch {stage}/{name}:{i} {old} vs {new}")
            print("PASS",stage,flush=True)
