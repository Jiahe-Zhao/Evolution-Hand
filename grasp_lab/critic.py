"""Static, pre-execution contact features and three-outcome neural critic."""
import numpy as np
import mujoco as mj
from functools import lru_cache
from pathlib import Path
from scipy.special import softmax
from failure import signature
WEIGHTS=Path('critic-v1.npz')

def features(m,h,o,target,mode,gain):
    d=mj.MjData(m)
    d.qpos[:m.nu]=target;d.qpos[-7:]=o['pos']
    mj.mj_fwdPosition(m,d)
    nf,ns=map(int,h[1:])
    scale=o['D']/2000
    shape=signature(o)
    center=np.array(o['pos'][:3])
    vec=[nf,ns,m.nu,1000*m.body_mass[:-1].sum(),gain,mode==3,mode==4,2*.00981*o['mass']*gain/o['mu'],*center,*o['com']]
    vec.extend(shape.reshape(8,8).mean(axis=1))
    dirs=[];pts=[]
    for finger in ['thumb','d0','d1','d2','d3','d4','palm']:
        if finger.startswith('d') and int(finger[1])>=nf-1:
            vec.extend([0]*14);continue
        if finger=='thumb':names=['link_1_'+str(k) for k in range(3)]
        elif finger=='palm':names=['palm_plate']
        else:names=[finger+'_'+str(k) for k in range(ns)]
        best=1
        for j,name in enumerate(names):
            ray=np.zeros(6)
            gap=mj.mj_geomDistance(m,d,m.geom(name).id,m.ngeom-1,.25,ray)
            if gap<best:best,seg,ray0=gap,j,ray
        pt=(ray0[3:]-center)/scale
        n=ray0[3:]-ray0[:3]
        n=n/max(np.linalg.norm(n),1e-10)*(-1 if best<0 else 1)
        touch=best<=.00005
        if touch:dirs.append(n);pts.append(pt)
        vec.extend([*o['digits'].get(finger,[100,100,0,0,0]),touch,seg/max(1,len(names)-1),np.clip(best/scale,-1,1),*pt,*n])
    vec.extend([len(pts),np.linalg.norm(np.sum(dirs,axis=0)),min([float(a@b) for a in dirs for b in dirs]+[1]),sum(p[2]<0 for p in pts),sum(n[2] for n in dirs),np.linalg.norm(np.sum([np.cross(p,n) for p,n in zip(pts,dirs)],axis=0))])
    return np.asarray(vec,float)

def forward(x,w):
    a=np.tanh(x@w[0]+w[1]);b=np.tanh(a@w[2]+w[3])
    return a,b,b@w[4]+w[5]

def weight_file(version):
    return {'v1':WEIGHTS,'v2':Path('critic-v2.npz'),'v3':Path('critic-v3.npz')}[version]

@lru_cache(maxsize=3)
def weights(version="v1"):
    with np.load(weight_file(version)) as f:return {k:f[k] for k in f.files}

def outputs(X,version):
    w=weights(version)
    x=np.clip((np.asarray(X)-w['mean'])/w['std'],-4,4)
    _,_,logits=forward(x,[w['w'+str(i)] for i in range(6)])
    return logits,float(w["temp"])

def predict(X,version="v1"):
    logits,temp=outputs(X,version)
    p=softmax(logits[:,:3]/temp,axis=-1)
    return np.column_stack([1-p[:,0],p[:,2]])

def details(X,version):
    if version!='v3':
        return [dict(hold=float(h),strict=float(s)) for h,s in predict(X,version)]
    from scipy.special import expit
    z,_=outputs(X,version)
    return [dict(hold=float(1-p[0]),strict=float(p[2]),branches=r[:9].tolist(),
                 slipMM=float(10*r[9]),penetration=float(r[10]))
            for p,r in zip(softmax(z[:,:3],axis=1),expit(z[:,3:]))]
