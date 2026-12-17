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
    for a in [26,28,29,30]:
        q=np.zeros((301,32));q[:,a]=np.linspace(*m.jnt_range[a],301);z=scan(q)
        for i,j in np.argwhere(z.max(0)>.8):
            x=np.rad2deg(q[z[:,i,j]>.8,a]);print('axis',a,names[i],names[j],x.min(),x.max(),z[:,i,j].max())
    for a in [8,26,28]:
        x=np.rad2deg(qset[:,a]);z=np.load('results/morphlab/sweep.npz')['deg0'][:,0]
        print('bins',a,[(round(x[k].min()),round(x[k].max()),round((z[k]>.8).mean(),3)) for k in np.array_split(x.argsort(),5)])
run()
