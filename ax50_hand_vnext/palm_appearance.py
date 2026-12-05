"""Independent Mineral v2 cosmetic palm: same rig and collision model."""
import numpy as np
from scipy.sparse import coo_matrix,diags
from .appearance import refined_vertices,COLOR,panel
from .visual import PrototypeVisualSkin

def smoothstep(t):
    t=np.clip(t,0,1);return t*t*(3-2*t)

def palm_vertices(skin,side):
    v,previous=refined_vertices(skin)
    before=v.copy();f=np.asarray(skin['faces']);names=[str(n) for n in skin['bone_names']]
    sign=1 if side=='left' else -1
    x=v[:,0];y=v[:,1];z=v[:,2]*sign
    def g(cx,cz,sx,sz):return np.exp(-.5*((x-cx)/sx)**2-.5*((z-cz)/sz)**2)
    top=smoothstep((y-.001)/.010)
    # Broad, shallow volume changes rather than a larger thenar lump.
    height=(.0025*g(.017,-.019,.016,.011)+.0028*g(.014,.030,.022,.009)
            -.0045*g(.023,.007,.020,.014))
    root_region=np.zeros(len(v))
    for d in [2,3,4,5]:
        root=np.asarray(skin['rest_body_q'])[names.index(f'link_{d}_1'),:3]
        cx,cz=root[0],root[2]*sign
        height += .0009*g(cx-.014,cz,.009,.007)
        height -= .0025*g(cx-.002,cz,.009,.007)
        root_region=np.maximum(root_region,g(cx,cz,.010,.010))
    v[:,1]+=height*top
    # Round the lower palm outline gently, without moving the rig or wrist.
    base=(1-smoothstep((x+.008)/.018))
    v[:,0]+=.0025*base*np.minimum(((z-.006)/.035)**2,1)
    # Longer mesh transition at MCP roots; the rest of each finger is unchanged.
    edges=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);edges=np.concatenate([edges,edges[:,::-1]])
    a=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(v),len(v))).tocsr();a.data[:]=1
    a=diags(1/np.maximum(np.asarray(a.sum(1)).ravel(),1))@a
    sculpt=v.copy()
    for _ in range(120):v += .35*root_region[:,None]*(a@v-v)
    delta=v-sculpt;dist=np.linalg.norm(delta,axis=1)
    v=sculpt+delta*np.minimum(1,.0018/np.maximum(dist,1e-15))[:,None]
    # Cosmetic displacement cap relative to the previous cosmetic version.
    delta=v-before;dist=np.linalg.norm(delta,axis=1)
    v=before+delta*np.minimum(1,.0045/np.maximum(dist,1e-15))[:,None]
    # Preserve orientation around the very tight original MCP crease triangles.
    # Reduce displacement locally rather than allowing the visual mesh to fold.
    delta=v-before
    reference=np.cross(before[f[:,1]]-before[f[:,0]],before[f[:,2]]-before[f[:,0]])
    alpha=np.ones(len(v))
    for correction in range(80):
        v=before+delta*alpha[:,None]
        normals=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
        bad=np.sum(reference*normals,axis=1)<=0
        if not bad.any():break
        alpha[np.unique(f[bad])]*=.65
        alpha=np.minimum(alpha,.75*alpha+.25*(a@alpha))
    else:
        raise RuntimeError('Palm surface orientation correction did not converge')
    delta=v-before
    return v,dict(version='mineral_palm_v2',orientation_correction_iterations=correction,max_change_from_v1_mm=float(np.linalg.norm(delta,axis=1).max()*1000),mean_change_from_v1_mm=float(np.linalg.norm(delta,axis=1).mean()*1000),max_offset_from_collision_source_mm=float(np.linalg.norm(v-skin['vertices'],axis=1).max()*1000),physics_changed=False)

def appearance_skin(hand):
    v,report=palm_vertices(hand.skin_arrays,hand.side)
    return PrototypeVisualSkin(hand.side,hand.body_names_all,hand.device,rest_vertices=v),report
