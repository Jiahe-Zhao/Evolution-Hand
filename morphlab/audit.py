"""Fixed wrist, CPU collision queries on the Newton-compiled Mineral V3."""
from morphlab.p0 import MineralV3Multi5GPUEnv, Path, json, np
import mujoco as mj

def run(coordinated=False):
    e=MineralV3Multi5GPUEnv('pebble07',num_envs=2)
    m=e.solver.mj_model;d=mj.MjData(m)
    def idx(name):return int(e.action_indices_np[e.action_names.index(name)])
    lat=[idx(f'digit_{i}_abduct') for i in range(2,6)]
    def body(n):return next(i for i in range(m.nbody) if m.body(i).name.endswith('link_'+n))
    tips=[body('1_2')]+[body(f'{i}_3') for i in range(2,6)]
    geoms=[int(np.flatnonzero(m.geom_bodyid==i)[0]) for i in tips]
    hand=set(range(1,1+e.hand_body_count))
    print('hand',e.hand_body_count,tips,lat,geoms,flush=True)
    def fk(q):
        d.qpos[:32]=q
        mj.mj_fwdPosition(m,d)
    rng=np.random.default_rng(1214);n=4096
    u=rng.random((n,32));qset=np.zeros_like(u)
    for i in range(2,6):
        a=idx(f'digit_{i}_flex_1');qset[:,a]=u[:,a]*1.2;qset[:,a+1]=u[:,a+1]*1.2;qset[:,a+2]=qset[:,a+1]*.65
    for name in ['thumb_sweep','thumb_axial','digit_1_flex_1','digit_1_flex_2']:
        a=idx(name);lo,hi=m.jnt_range[a];qset[:,a]=lo+(hi-lo)*u[:,a]
    m.jnt_range[lat]=0
    gs=np.where(np.isin(m.geom_bodyid,list(hand)))[0]
    names=[m.body(m.geom_bodyid[g]).name.split('link_')[-1] for g in gs]
    print(names,e.action_names,e.action_indices_np,flush=True)
    out=Path('results/morphlab');out.mkdir(exist_ok=True,parents=True)
    def scan(qs):
        z=np.zeros((len(qs),len(gs),len(gs)))
        for k,q in enumerate(qs):
            fk(q)
            for c in d.contact:
                if c.dist>=0:continue
                i,j=sorted(c.geom)
                if i in gs and j in gs:
                    i,j=np.searchsorted(gs,[i,j]);z[k,i,j]=max(z[k,i,j],-1000*c.dist)
        return z
    z=scan(qset);hits=z>.8
    print('base',hits.any((1,2)).sum(),np.max(abs(z.max((1,2))-np.load(out/'sweep.npz')['deg0'][:,0])),flush=True)
    pairs=np.argwhere(hits.sum(0)>0);pairs=sorted(pairs,key=lambda p:-hits[:,p[0],p[1]].sum())
    for i,j in pairs:print(names[i],names[j],hits[:,i,j].sum(),z[:,i,j].max(),flush=True)
    vs={}
    for mode in ['open','noThumb','onlyThumb','halfThumb','noSweep','noAxial','noFlex','sync','halfLong','halfAll']:
        q=qset.copy()
        if mode=='open':q*=0
        if mode=='noThumb':q[:,26:]=0
        if mode=='onlyThumb':q[:,:26]=0
        if mode=='halfThumb':q[:,26:]*=.5
        if mode=='noSweep':q[:,26]=0
        if mode=='noAxial':q[:,28]=0
        if mode=='noFlex':q[:,29:31]=0
        if mode=='sync':
            for a in [13,18,23]:q[:,a:a+3]=q[:,8:11]
        if mode=='halfLong':q[:,:26]*=.5
        if mode=='halfAll':q*=.5
        vs[mode]=scan(q).max((1,2));print(mode,(vs[mode]>.8).sum(),flush=True)
    examples=[]
    for i,j in pairs[:8]:
        ids=np.where(hits[:,i,j])[0];k=ids[np.argsort(z[ids,i,j])[len(ids)//2]];fk(qset[k]);verts=[]
        for g in gs:
            l=m.geom_dataid[g];a=m.mesh_vertadr[l];verts.append((m.mesh_vert[a:a+m.mesh_vertnum[l]]@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g])*1000)
        c=min((c for c in d.contact if set(c.geom)=={gs[i],gs[j]}),key=lambda c:c.dist)
        examples.append([int(k),int(i),int(j),[v.tolist() for v in verts],(1000*c.pos).tolist()])
    (out/'poses.json').write_text(json.dumps(examples))
    np.savez_compressed(out/'audit.npz',names=names,z=z,q=qset,**vs)
run()
