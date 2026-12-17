"""Single-factor changes on frozen H-series XML, paired with topology E."""
import sys
from bench_topology import *
from physics import model,bank,schema,ET,mj,fmt
from scipy.spatial.transform import Rotation
import numpy as np
from functools import lru_cache
from dataclasses import dataclass

@dataclass(frozen=True)
class Variant:
    hand:str='H54'
    torque:str=''
    arc:float=0
    couple:bool=False
    sync:bool=False
    size_mm:int=50
    check_mount:bool=False
    dx:float=0
    dz:int=0
    ry:float=0
    rz:float=0

V={h:Variant(h) for h in ('H54','H64','H53','H52')}
V.update(six_match=Variant('H64',torque='match'),six_shift=Variant('H64',torque='shift'),
         five_low=Variant(torque='low'),three_short=Variant('H53',arc=3),
         four_short=Variant(arc=3),four_link=Variant(couple=True),
         four_short_link=Variant(arc=3,couple=True))
for key,step in [('dx',5),('dz',4),('ry',7.5),('rz',7.5)]:
    for sign,k in [('+',1),('-',-1)]:V[key+sign]=Variant(**{key:k*step})
V.update(link_sync=Variant(couple=True,sync=True),free_sync=Variant(sync=True))
WORK=Path('runs/structure')
@lru_cache(None)
def refcap(h):
    return float(create(config(h,'E'),h,0)[0].actuator_forcerange[0,1])

def build(key,i,stone_seed=SEED):
    v=V[key];h=v.hand;c=dict(config(h,'E'),size=v.size_mm)
    o=bank(stone_seed,i,'rock',mass=c['mass'],D=c['size'],mu=c['mu']);o['digits']={}
    def edit(x):
        if v.check_mount:
            contact=x.find('contact')
            contact.remove(contact.find("exclude[@body1='palm'][@body2='link_1_0']"))
        if v.dx or v.dz or v.ry or v.rz:
            root=x.find(".//body[@name='thumb_cmc_base']")
            root.set('pos',fmt(np.fromstring(root.get('pos'),sep=' ')+np.array([v.dx,0,v.dz])*.001))
            if v.ry or v.rz:
                root.set('quat',fmt(np.roll(Rotation.from_euler('yz',[v.ry,v.rz],degrees=True).as_quat(),1)))
        if v.couple:
            eq=ET.SubElement(x,'equality')
            for j in range(4):
                ET.SubElement(eq,'joint',joint1=f'bend_{j}_3',joint2=f'bend_{j}_2',
                     polycoef='0 1 0 0 0',solref='0.003 1',solimp='0.99 0.999 0.001')
    m=model(h,o,edit)
    z=schema(m);b=np.array(z['bend']);spread=np.array(z['spread'])
    assert np.array_equal(m.actuator_trnid[:,0],np.arange(m.nu))
    if v.arc:m.jnt_range[b,1]=v.arc/b.shape[1]
    cap=m.actuator_forcerange
    if v.torque=='shift':
        # Trade spread capacity for flexion without changing thumb or total.
        add=refcap('H54')-refcap('H64')
        cap[b]*=refcap('H54')/refcap('H64')
        cap[spread]*=(refcap('H64')-4*add)/refcap('H64')
    if v.torque in ('match','low'):
        cap[:]*=refcap('H54' if v.torque=='match' else 'H64')/cap[0,1]
    assert (cap[:,1]>0).all() and m.neq==int(v.couple)*4
    return m,o,b,spread

def trial(key,i,stone_seed=SEED):
    v=V[key];h=v.hand;m,o,b,spread=build(key,i,stone_seed)
    if v.sync:o['_sync_pairs']=b[:,-2:]
    q,initial,remaining=calibrate(m,o);o['pregrasp']=q.tolist()
    lim=m.actuator_forcerange[:,1]
    row=dict(key=key,hand=h,size_mm=o['D'],object_mass=m.body_mass[-1],radius=m.geom_rbound[-1],case=i+1,stone=o['stone'],pos=o['pos'],com=o['com'],
         pre=q,remaining=remaining,dof=m.nu,neq=m.neq,torque=lim.sum(),
         bend=lim[b[0,0]],spread=lim[spread[0]],thumb=lim[-5:].sum(),
         arc=m.jnt_range[b[0],1].sum(),mass=m.body_mass[:-1].sum(),
         base=m.body('thumb_cmc_base').pos,quat=m.body('thumb_cmc_base').quat,
         attempts=[],motion=[])
    if remaining:return row
    def factory(k):
        pos=[];loads=[]
        def record(t,d,f):
            pos.append(d.qpos[b]);loads.append(abs(d.actuator_force.copy())/lim)
        record.stride=1
        def save():
            p=np.asarray(pos);r=np.asarray(loads)
            row['motion'].append(dict(arc_max=float(p.sum(2).max()),
                link_error=float(abs(p[:,:,-1]-p[:,:,-2]).max()),
                any_sat=int((r>=.999999).any(1).sum()),
                bend_sat=int((r[:,b]>=.999999).any((1,2)).sum()),
                spread_sat=int((r[:,spread]>=.999999).any(1).sum()),
                thumb_sat=int((r[:,-5:]>=.999999).any(1).sum()),
                peak_load=float(r.max()),bend_load=float(r[:,b].max()),steps=len(pos)))
        return record,save
    row['attempts']=attempts(dict(config(h,'E'),_hand=h,size=v.size_mm),m,o,i,False,factory)['attempts']
    return row
def job(key,i,stone_seed=SEED,dest=WORK):
    row=trial(key,i,stone_seed);p=dest/f'{key}_{i}.json'
    tmp=p.with_suffix('.tmp');tmp.write_bytes(dump(row));tmp.replace(p)
    return key,i,len(row['attempts'])
if __name__=='__main__':
    WORK.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    variants=sys.argv[1:] or V
    with ProcessPoolExecutor(max_workers=int(os.getenv('WORKERS','7'))) as pool:
        fs=[pool.submit(job,k,i) for i in range(N) for k in variants if not (WORK/f'{k}_{i}.json').exists()]
        for n,f in enumerate(as_completed(fs)):print(n+1,round(time.monotonic()-start,1),*f.result(),flush=True)
