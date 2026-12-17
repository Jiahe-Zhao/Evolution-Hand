"""Build with the headers and runtime of the active Linux MuJoCo wheel."""
from pathlib import Path
import os
import subprocess
import mujoco

def build():
    root = Path(mujoco.__file__).parent
    library = root / f"libmujoco.so.{mujoco.__version__}"
    out = Path("results/p33b/rr.so")
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([os.getenv("CC","cc"), "-O3", "-fPIC", "-shared",
                    "-I", str(root / "include"), "morphlab/p33rr.c", str(library),
                    f"-Wl,-rpath,{root}", "-lm", "-o", str(out)], check=True)

if __name__ == "__main__":
    build()
