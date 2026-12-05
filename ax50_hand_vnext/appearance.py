"""Opt-in visual surface refinement. Never supplied to the physics builder."""
import numpy as np
from scipy.sparse import coo_matrix, diags
from .visual import PrototypeVisualSkin

COLOR = (202, 207, 210)  # pearl grey silicone; no per-finger debug colors

def refined_vertices(skin, iterations=100):
    original=np.asarray(skin['vertices'],dtype=float)
    faces=np.asarray(skin['faces'])
    edges=np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    edges=np.concatenate([edges,edges[:,::-1]])
    adjacency=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(original),len(original))).tocsr()
    adjacency.data[:]=1.
    adjacency=diags(1/np.maximum(np.asarray(adjacency.sum(1)).ravel(),1))@adjacency
    v=original.copy()
    # Taubin-like alternating smoothing removes joint collars and palm-edge facets
    # without the large shrinkage of plain repeated Laplacian smoothing.
    for _ in range(iterations):
        v += .55*(adjacency@v-v)
        v -= .53*(adjacency@v-v)
    for _ in range(24):
        v += .35*(adjacency@v-v)
    names=[str(x) for x in skin['bone_names']]
    weights=np.asarray(skin['weights']);ids=np.asarray(skin['bone_indices'])
    owner=ids[np.arange(len(v)),weights.argmax(1)]
    palm=np.array([names[i] in ['link_palm','link_0_0','thenar'] or names[i].endswith('_0') for i in owner])
    cap=np.where(palm,.0015,.0008)
    delta=v-original;dist=np.linalg.norm(delta,axis=1)
    v=original+delta*np.minimum(1,cap/np.maximum(dist,1e-15))[:,None]
    return v,dict(max_display_displacement_mm=float(np.linalg.norm(v-original,axis=1).max()*1000),mean_display_displacement_mm=float(np.linalg.norm(v-original,axis=1).mean()*1000),palm_cap_mm=1.5,finger_cap_mm=.8,iterations=iterations,physics_geometry_changed=False)

def appearance_skin(hand):
    vertices,report=refined_vertices(hand.skin_arrays)
    visual=PrototypeVisualSkin(hand.side,hand.body_names_all,hand.device,rest_vertices=vertices)
    return visual,report

_NORMAL_GRAPH = {}
def panel(parts, camera):
    """Smooth area-weighted normals across the continuous surface, no color seams."""
    from smooth_render import draw
    from PIL import Image
    b,sc,off=camera
    im=np.full((448,600,3),244,np.uint8);depth=np.full((448,600),-np.inf)
    for vertices,faces,color,name in parts:
        p=np.ascontiguousarray(vertices@b*sc+off,dtype=np.float64)
        f=np.ascontiguousarray(faces,dtype=np.int64)
        key=(len(vertices),len(faces))
        if key not in _NORMAL_GRAPH:
            edges=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);edges=np.concatenate([edges,edges[:,::-1]])
            a=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(p),len(p))).tocsr();a.data[:]=1
            _NORMAL_GRAPH[key]=diags(1/np.maximum(np.asarray(a.sum(1)).ravel(),1))@a
        cross=np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]])
        n=np.zeros_like(p)
        for j in range(3):np.add.at(n,f[:,j],cross)
        for _ in range(10):n=.5*n+.5*(_NORMAL_GRAPH[key]@n)
        n=np.ascontiguousarray(n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12))
        c=np.ascontiguousarray(color,dtype=np.float64)
        draw(*(a.ctypes.data for a in [im,depth,p,f,c,n]),600,448,len(f))
    return Image.fromarray(im)
