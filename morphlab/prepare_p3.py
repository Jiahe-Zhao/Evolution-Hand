"""Rebuild local binary templates before loading the P3 morphology generator."""
from pathlib import Path
import mujoco as mj

if __name__ == "__main__":
    for stem in ["wrap/H00/T5", "p1topo/T4", "p1topo/T5", "p1topo/T6"]:
        path = Path("results") / stem
        model = mj.MjModel.from_xml_path(str(path.with_suffix(".xml")))
        mj.mj_saveModel(model, str(path.with_suffix(".mjb")), None)
    from morphlab import p33hand
    print("P3 parameters:", p33hand.keys)
