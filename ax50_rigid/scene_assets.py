"""Extract scene objects without importing legacy hand actions or controllers."""
from pathlib import Path
import hashlib
import tempfile
import json
import xml.etree.ElementTree as ET
from portable_runtime import parse_scene_xml
ROOT=Path(__file__).resolve().parents[1]


def extract_objects(scene):
    registry=json.loads((ROOT/'configs/newton_scenes.json').read_text())
    source=ROOT/registry[scene]['xml']
    tree=parse_scene_xml(source);root=tree.getroot();world=root.find('worldbody')
    hand=world.find("body[@name='diagnostic_world']")
    if hand is None:raise ValueError(f'{scene}: missing known legacy hand root')
    removed_names={x.get('name') for x in hand.iter() if x.get('name')}
    world.remove(hand)
    removed={}
    # Preserve object-only mechanisms, including screw coupling and explicit contacts.
    for tag in ('actuator','contact','equality','sensor','tendon'):
        block=root.find(tag)
        if block is None:continue
        removed[tag]=0
        for element in list(block):
            if any(value in removed_names for x in element.iter() for key,value in x.attrib.items() if key!='name'):
                block.remove(element);removed[tag]+=1
    # Whole-model state vectors contain legacy joint coordinates and cannot be reused.
    for block in list(root.findall('keyframe')):root.remove(block)
    assets=root.find('asset');used={g.get('mesh') for g in world.iter('geom') if g.get('mesh')}
    if assets is not None:
        for node in list(assets):
            if node.tag=='mesh' and node.get('name') not in used:assets.remove(node)
    # Old drivers must not remain and drive unrelated AX50 indices.
    act=root.find('actuator')
    if act is not None and len(act):raise ValueError(f'{scene}: object actuators need an explicit adapter')
    names={x.get('name') for x in root.iter() if x.get('name')}
    for tag,attrs in [('contact',('geom1','geom2','body1','body2')),('equality',('joint1','joint2','body1','body2'))]:
        block=root.find(tag)
        if block is not None:
            for node in block:
                for key in attrs:
                    if node.get(key) and node.get(key) not in names:raise ValueError(f'{scene}: dangling {key}={node.get(key)}')
    target=ROOT/'outputs/ax50_scene_objects'/f'{scene}.xml';target.parent.mkdir(parents=True,exist_ok=True)
    ET.indent(tree,space=' ')
    with tempfile.NamedTemporaryFile(dir=target.parent,suffix='.xml',delete=False) as file:
        temporary=Path(file.name);tree.write(file,encoding='utf-8',xml_declaration=True)
    temporary.replace(target)
    audit=dict(scene=scene,source=str(source.relative_to(ROOT)),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),object_xml=str(target.relative_to(ROOT)),removed=removed,object_bodies=[b.get('name') for b in world.iter('body')],object_joints=[j.get('name') for j in world.iter('joint')],static_geoms=[g.get('name') for g in world.findall('geom')],object_meshes=sorted(used),equality_count=len(root.find('equality')) if root.find('equality') is not None else 0)
    target.with_suffix('.json').write_text(json.dumps(audit,indent=2));return target,audit
