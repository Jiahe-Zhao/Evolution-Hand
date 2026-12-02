"""Geometry clearance and depth guard for the fixed AX50 pebble scene."""
import itertools
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

class StoneClearance:
    def __init__(self, xml):
        root = ET.parse(xml).getroot()
        self.vertices = []
        for geom in root.find(".//body[@name='item']").findall('geom'):
            kind = geom.get('type')
            if kind == 'mesh':
                mesh = root.find(f".//mesh[@name='{geom.get('mesh')}']")
                vertices = np.fromstring(mesh.get('vertex'), sep=' ').reshape(-1, 3)
                vertices *= np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
            elif kind == 'box':
                vertices = np.array(list(itertools.product([-1, 1], repeat=3))) * np.fromstring(geom.get('size'), sep=' ')
            else:
                raise ValueError(f'Unsupported stone collider: {kind}')
            if geom.get('quat'):
                q = np.fromstring(geom.get('quat'), sep=' ')
                rotation = Rotation.from_quat(q[[1, 2, 3, 0]])
            else:
                rotation = Rotation.from_euler('xyz', np.fromstring(geom.get('euler', '0 0 0'), sep=' '))
            self.vertices.append(rotation.apply(vertices) + np.fromstring(geom.get('pos', '0 0 0'), sep=' '))
        self.vertices = np.vstack(self.vertices)
        tray = root.find(".//geom[@name='tray']")
        self.top = np.fromstring(tray.get('pos'), sep=' ')[2] + np.fromstring(tray.get('size'), sep=' ')[2]

    def mm(self, pose):
        vertices = Rotation.from_quat(pose[3:]).apply(self.vertices) + pose[:3]
        return float((vertices[:, 2].min() - self.top) * 1000)

class DepthGuard:
    """Hysteretic depth guard; defaults preserve the .74/.70 mm profile."""
    def __init__(self, trigger_mm=.74, release_mm=.70):
        if not 0 < release_mm < trigger_mm < .8:
            raise ValueError("Depth guard requires 0 < release < trigger < 0.8 mm")
        self.trigger_mm = trigger_mm
        self.release_mm = release_mm
        self.active = False

    def update(self, depth_mm):
        if depth_mm >= self.trigger_mm:
            self.active = True
        elif depth_mm <= self.release_mm:
            self.active = False
        return self.active

    def limit_closure(self, delta):
        if self.active:
            # 0.01 mm release per 50 ms control update, unchanged torque caps.
            return np.minimum(delta, -.00001)
        return delta
