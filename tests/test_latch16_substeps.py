"""GPU regression for substep audit, crossing order, hold continuity and reset."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/nov20/ax50_rl_latch16'))
import numpy as np
from latch16_env import wp, _audit_latch_kernel, Latch16TactileEnv

def run():
    device='cuda:0'
    q=wp.array([0.,0.],dtype=float,device=device)
    sb=wp.array([0,-1],dtype=int,device=device)
    n=wp.array([1],dtype=int,device=device)
    s0=wp.array([0],dtype=int,device=device);s1=wp.array([1],dtype=int,device=device)
    f=wp.zeros(1,dtype=wp.spatial_vector,device=device)
    dist=wp.array([-.0009],dtype=float,device=device)
    stats=wp.zeros(6,dtype=float,device=device);flags=wp.zeros(1,dtype=int,device=device)
    def tick(bolt,lid):
        q.assign(np.array([bolt/1000.,np.deg2rad(lid)],np.float32))
        wp.launch(_audit_latch_kernel,dim=1,inputs=[q,0,1,sb,n,s0,s1,f,dist,1,.00025,stats,flags],device=device)
    tick(9,4)
    a=stats.numpy();assert a[0]>.8 and a[3]>=3 and flags.numpy()[0]==1,a
    stats.zero_();flags.zero_();dist.assign(np.array([0.],np.float32))
    tick(9,0)
    for _ in range(1200):tick(9,65)
    assert stats.numpy()[5]>=.29999
    tick(9,59);assert stats.numpy()[5]==0
    tick(9,65);assert stats.numpy()[5]<.001
    env=Latch16TactileEnv(randomize=False,max_steps=5)
    env.reset(randomize=False)
    env._audit_bad.assign(np.array([1],np.int32))
    obs,r,done,info=env.step(np.zeros(27,np.float32))
    assert done and r==-20 and np.isfinite(obs).all() and not info['finite']
    env.reset(randomize=False)
    obs,r,done,info=env.step(np.zeros(27,np.float32))
    assert info['finite'] and info['physical_ok'] and not done
    print('PASS: crossing substep, zero-force penetration, continuous hold, nonfinite rejection, reset')
if __name__=='__main__':run()
