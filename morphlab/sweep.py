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
    def pen():
        a=d.contact.dist<0
        b=m.geom_bodyid[d.contact.geom[a]]
        return max([0.]+[-1000*x for x,(i,j) in zip(d.contact.dist[a],b) if i in hand and j in hand])
    fk(np.zeros(32));local=[]
    for g,b in zip(geoms,tips):
        k=m.geom_dataid[g];a=m.mesh_vertadr[k];v=m.mesh_vert[a:a+m.mesh_vertnum[k]]@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
        # Fixed distal cap landmark, farthest decile from last flexion joint.
        dist=np.linalg.norm(v-d.xanchor[m.body_jntadr[b]],axis=1)
        local.append((v[dist>=np.quantile(dist,.9)].mean(0)-d.xpos[b])@d.xmat[b].reshape(3,3))
    def points():return (d.xpos[tips]+np.einsum('nij,nj->ni',d.xmat[tips].reshape(-1,3,3),local))*1000
    shift=np.array([1,1/3,-1/3,-1]);q=np.zeros(32);q[lat]=shift*.01;fk(q);p=points();plus=np.linalg.norm(p[1]-p[4]);fk(-q);p=points()
    if np.linalg.norm(p[1]-p[4])>plus:shift=-shift
    rng=np.random.default_rng(1214);n=4096
    u=rng.random((n,32));qset=np.zeros_like(u)
    for i in range(2,6):
        a=idx(f'digit_{i}_flex_1');qset[:,a]=u[:,a]*1.2;qset[:,a+1]=u[:,a+1]*1.2;qset[:,a+2]=qset[:,a+1]*.65
    for name in ['thumb_sweep','thumb_axial','digit_1_flex_1','digit_1_flex_2']:
        a=idx(name);lo,hi=m.jnt_range[a];qset[:,a]=lo+(hi-lo)*u[:,a]
    rows=[];data={}
    for deg in [0,5,10,15,20]:
        r=np.deg2rad(deg);m.jnt_range[lat]=[-r,r];qset[:,lat]=(2*u[:,lat]-1)*r
        if coordinated:qset[:,lat]=u[:,lat[0],None]*shift*r
        q=np.zeros(32);q[lat]=shift*r;fk(q);p=points();span=np.linalg.norm(p[1]-p[4]);spread_pen=pen()
        z=[]
        for qs in qset:
            fk(qs);x=points();z.append([pen(),*np.linalg.norm(x[1:]-x[0],axis=1)])
        z=np.array(z);valid=z[:,0]<=.8;data[f'deg{deg}']=z
        row=dict(deg=deg,span_mm=span,spread_pen_mm=spread_pen,invalid_pct=100*(1-valid.mean()),valid=int(valid.sum()),min_dist_mm=z[valid,1:].min(0).tolist(),near20_count=(z[valid,1:]<20).sum(0).tolist(),limit_hits=int((abs(qset[:,lat])>.95*r).sum()))
        print(row,flush=True);rows.append(row)
    out=Path('results/morphlab');out.mkdir(exist_ok=True,parents=True);stem='fan' if coordinated else 'sweep';np.savez_compressed(out/(stem+'.npz'),**data);(out/(stem+'.json')).write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--fan',action='store_true')
    run(parser.parse_args().fan)
