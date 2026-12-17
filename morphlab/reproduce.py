"""Validate P4.2D from the project root in a disposable directory."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
def run(mode):
    if not __debug__:
        raise RuntimeError("Do not use Python -O for research validation")
    env = dict(os.environ, PYTHONPATH=str(ROOT), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="morphlab-") as work:
        work = Path(work)
        def py(*args, cwd=work):
            subprocess.run([sys.executable,*args],cwd=cwd,env=env,check=True)
        out = work / "results/p42d"
        out.mkdir(parents=True)
        ref = ROOT / "results/p42d"
        if mode == "full":
            shutil.copytree(ROOT / "results/p41",work / "results/p41")
            (work/"morphlab").symlink_to(ROOT/"morphlab",target_is_directory=True)
            py("-m","morphlab.build_rr")
            py("-m","morphlab.p42d")
            py("-m","morphlab.p42d","confirm")
        else:
            for file in [*ref.glob("run*.csv"),*ref.glob("objects*.json")]:
                shutil.copy(file,out)
        for args, prefix in [((),""),(("confirm",),"confirm_")]:
            py(str(ref/"analyze.py"),*args,cwd=out)
            for table in ["cases","summary"]:
                name = prefix + table + ".csv"
                with (out/name).open() as got, (ref/name).open() as expected:
                    if list(csv.reader(got)) != list(csv.reader(expected)):
                        raise ValueError(f"Results differ: {name}")
        if mode != "stats":
            if mode != "full":
                (work/"morphlab").symlink_to(ROOT/"morphlab",target_is_directory=True)
                shutil.copytree(ROOT/"results/p41",work/"results/p41")
                py("-m","morphlab.build_rr")
            shutil.copytree(ROOT/"results/p1topo",work/"results/p1topo")
            py("-m","morphlab.p41")
            py(str(ROOT/"results/p41/verify.py"))
            py("-m","morphlab.audit42d")
        print("PASS",mode)
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["stats","audit","full"])
    run(parser.parse_args().mode)
