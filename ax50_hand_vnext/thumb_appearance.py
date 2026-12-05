"""Mineral v3: thumb-root continuity. Cosmetic only, previous versions retained."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix,diags
from .palm_appearance import palm_vertices,smoothstep
from .appearance import COLOR,panel
from .visual import PrototypeVisualSkin

def thumb_vertices(skin,side):
    v,_=palm_vertices(skin,side);before=v.copy()
    names=[str(n) for n in skin['bone_names']];ids=np.asarray(skin['bone_indices']);weights=np.asarray(skin['weights']);rest=np.asarray(skin['rest_body_q']);f=skin['faces']
    influence=lambda name:np.sum(weights*(ids==names.index(name)),axis=1)
    wthumb=influence('link_1_1');wbase=influence('link_1_0');windex=influence('link_2_0')
    # Slightly oval proximal thumb, with its distal pad and bone length preserved.
    q=rest[names.index('link_1_1')];rot=Rotation.from_quat(q[3:]);local=rot.inv().apply(v-q[:3])
    t=np.exp(-.5*((local[:,2]-.009)/.013)**2)
    adjusted=local.copy();adjusted[:,0]*=1-.04*t;adjusted[:,1]*=1-.12*t
    v+=wthumb[:,None]*rot.apply(adjusted-local)
    sign=1 if side=='left' else -1
    x,y,z=before[:,0],before[:,1],before[:,2]*sign
    def g(cx,cz,sx,sz):return np.exp(-.5*((x-cx)/sx)**2-.5*((z-cz)/sz)**2)
    # Spread existing proximal palm toward thumb MCP; do not fill distal webspace.
    region=g(.039,-.026,.018,.013)*(1-smoothstep((x-.052)/.016))
    envelope=region*(wbase+.45*windex)
    v[:,0]+=.0022*envelope
    v[:,2]-=sign*.0032*envelope
    v[:,1]-=.0014*envelope*smoothstep((y-.006)/.014)
    # Soften only the thumb MCP collar.
    edges=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);edges=np.concatenate([edges,edges[:,::-1]])
    a=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(v),len(v))).tocsr();a.data[:]=1
    a=diags(1/np.maximum(np.asarray(a.sum(1)).ravel(),1))@a
    region2=g(q[0],q[2]*sign,.010,.010)*(wbase+wthumb)
    sculpt=v.copy()
    for _ in range(45):v+=.3*region2[:,None]*(a@v-v)
    delta=v-sculpt;norm=np.linalg.norm(delta,axis=1);v=sculpt+delta*np.minimum(1,.0009/np.maximum(norm,1e-15))[:,None]
    # Leave all four non-thumb phalange display vertices unchanged.
    owner=ids[np.arange(len(v)),weights.argmax(1)]
    four=np.isin(owner,[names.index(f'link_{d}_{s}') for d in [2,3,4,5] for s in [1,2,3]])
    distal_thumb=owner==names.index("link_1_2")
    v[four|distal_thumb]=before[four|distal_thumb]
    delta=v-before;reference=np.cross(before[f[:,1]]-before[f[:,0]],before[f[:,2]]-before[f[:,0]])
    alpha=np.ones(len(v))
    for correction in range(80):
        v=before+delta*alpha[:,None]
        normals=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
        bad=np.sum(reference*normals,axis=1)<=0
        if not bad.any():break
        alpha[np.unique(f[bad])]*=.65;alpha=np.minimum(alpha,.75*alpha+.25*(a@alpha))
    else:raise RuntimeError('thumb surface orientation correction did not converge')
    delta=v-before
    prox=(wthumb>.99)
    oldlocal=rot.inv().apply(before[prox]-q[:3]);newlocal=rot.inv().apply(v[prox]-q[:3])
    report=dict(version='mineral_thumb_v3',max_change_from_v2_mm=float(np.linalg.norm(delta,axis=1).max()*1000),mean_change_from_v2_mm=float(np.linalg.norm(delta,axis=1).mean()*1000),distal_thumb_max_change_mm=float(np.linalg.norm(delta[distal_thumb],axis=1).max()*1000),four_finger_max_change_mm=float(np.linalg.norm(delta[four],axis=1).max()*1000),proximal_thumb_before_xyz_mm=(np.ptp(oldlocal,axis=0)*1000).tolist(),proximal_thumb_after_xyz_mm=(np.ptp(newlocal,axis=0)*1000).tolist(),max_offset_from_collision_source_mm=float(np.linalg.norm(v-skin['vertices'],axis=1).max()*1000),rest_faces_flipped=0,orientation_correction_iterations=correction,physics_changed=False)
    return v,report

def appearance_skin(hand):
    v,report=thumb_vertices(hand.skin_arrays,hand.side)
    return PrototypeVisualSkin(hand.side,hand.body_names_all,hand.device,rest_vertices=v),report
