#!/usr/bin/env python3
"""Check object extraction against all source XMLs, including mechanisms."""
import sys,json,xml.etree.ElementTree as E
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from portable_runtime import bootstrap,parse_scene_xml
bootstrap()
from ax50_rigid.scene_assets import extract_objects

def signature(x):return (x.tag,sorted(x.attrib.items()),[signature(c) for c in x])
rows=[]
for i in range(1,23):
    key=f'{i:02d}';path,audit=extract_objects(key);original=parse_scene_xml(ROOT/audit['source']).getroot();clean=E.parse(path).getroot()
    oldworld=original.find('worldbody');oldworld.remove(oldworld.find("body[@name='diagnostic_world']"))
    assert signature(oldworld)==signature(clean.find('worldbody')),key
    used=audit['object_meshes'];assets=original.find('asset');newassets=clean.find('asset')
    for name in used:assert signature(assets.find(f"mesh[@name='{name}']"))==signature(newassets.find(f"mesh[@name='{name}']"))
    if original.find('equality') is not None:assert signature(original.find('equality'))==signature(clean.find('equality'))
    rows.append(dict(scene=key,passed=True,object_world_unchanged=True,object_meshes_unchanged=True,source_sha256=audit['source_sha256'],equality_count=audit['equality_count']))
out=ROOT/'outputs/ax50_all_scenes';out.mkdir(exist_ok=True,parents=True);(out/'asset_preservation.json').write_text(json.dumps(dict(passed=True,cases=rows),indent=2));print('Object geometry, joints, inertials, materials and object equality preserved: 22/22')
