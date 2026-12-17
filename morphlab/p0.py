"""Run from checkout root: .venv/bin/python -m morphlab.p0"""
import json
from pathlib import Path
import numpy as np
import mineral_paths
from env_multi9_gpu import MineralV3Multi5GPUEnv
import newton
import warp as wp
import torch
from mujoco_warp._src.support import contact_force

G = 9.81

def set_g(e, g):
    e.model.set_gravity((0.,0.,-g))
    e.solver.mj_model.opt.gravity[:] = [0,0,-g]
    e.solver.mjw_model.opt.gravity.fill_(wp.vec3(0.,0.,-g))

def measure(e):
    s=e.solver
    m,d=s.mjw_model,s.mjw_data
    n=int(d.nacon.numpy()[0])
    if not 0<n<=d.contact.worldid.size: raise ValueError(n)
    ids=wp.array(np.arange(n,dtype=np.int32),device=e.device)
    out=wp.empty(n,dtype=wp.spatial_vector,device=e.device)
    contact_force(m,d,ids,True,out)
    f=out.numpy()[:,:3]
    c=d.contact
    w=c.worldid.numpy()[:n]; b=s.mj_model.geom_bodyid[c.geom.numpy()[:n]]
    addr=c.efc_address.numpy()[:n,0]; dim=c.dim.numpy()[:n]
    frame=c.frame.numpy()[:n]; mu=c.friction.numpy()[:n]; raw=d.efc.force.numpy()
    valid=(addr>=0)&(dim==3)
    if int(m.opt.cone)!=0 or not valid.any(): raise ValueError('expected pyramidal 3D contacts')
    p=raw[w[valid,None],addr[valid,None]+np.arange(4)]
    ref=np.stack([p.sum(1),(p[:,0]-p[:,1])*mu[valid,0],(p[:,2]-p[:,3])*mu[valid,1]],1)
    err=np.max(abs(f[valid]-np.einsum('ni,nij->nj',ref,frame[valid])))
    net=np.zeros((e.num_envs,s.mj_model.nbody,3))
    np.add.at(net,(w,b[:,0]),-f); np.add.at(net,(w,b[:,1]),f)
    return net, float(err),float(np.max(abs(ref[:,1:])))

def run(plane=False):
    if plane:
        import xml.etree.ElementTree as ET
        from tempfile import TemporaryDirectory
        from env_multi9_gpu import SCENE_CONFIGS
        tmp=TemporaryDirectory()
        cfg=SCENE_CONFIGS['pebble07']; original=cfg['xml']
        tree=ET.parse(original); tray=tree.find('.//geom[@name="tray"]')
        x,y,z=map(float,tray.get('pos').split())
        tray.set('pos',f'{x} {y} {z+float(tray.get("size").split()[2])}')
        tray.set('type','plane'); cfg['xml']=str(Path(tmp.name)/'reference.xml');tree.write(cfg['xml'])
    e=MineralV3Multi5GPUEnv('pebble07',num_envs=2,seed=999)
    if plane:cfg["xml"]=original;tmp.cleanup()
    m=e.solver.mj_model
    names=['item','neighbor1','neighbor2']
    bodies=[next(i for i in range(m.nbody) if m.body(i).name.split('_')[-1]==name) for name in names]
    mass=m.body_mass[bodies]
    q0=e.q_view.clone()
    def drop():
        e.q_view.copy_(q0); e.qd_view.zero_()
        e.q_view[0,-21:-18]+=torch.tensor([.4,0,.15],device='cuda')
        newton.eval_fk(e.model,e.state.joint_q,e.state.joint_qd,e.state)
        z=e.q_view[0,-19].item()
        wp.capture_launch(e.step_graph)
        return (z-e.q_view[0,-19].item())*1000
    baseline=drop();set_g(e,G); fall=drop()
    print('drop',baseline,fall,flush=True)
    samples=[];errors=[];shear=[]
    for i in range(20):wp.capture_launch(e.step_graph)
    for i in range(200):
        src,dst=(e.state,e.nxt) if i%2==0 else (e.nxt,e.state)
        e.solver.step(src,dst,e.control,None,e.sim_dt)
        net,err,tan=measure(e); errors.append(err);shear.append(tan)
        samples.append(net[1,bodies,2])
    tail=np.array(samples).reshape(10,20,3).mean(1); expected=mass*G
    print("instant CV",np.std(samples,0)/expected); print('static',expected,tail.mean(0),tail.std(0),max(errors),max(shear))
    checks={'drop':abs(fall-1.962)<.15,'support':bool(np.all(abs(tail.mean(0)/expected-1)<.05)), 'steady':bool(np.all(tail.std(0)/expected<.05)), 'decode':max(errors)<1e-5 and max(shear)>1e-6}
    # Newton free joint translational velocity at COM: independent impulse test.
    j=int(m.jnt_dofadr[m.body_jntadr[bodies[0]]])
    e.qd_view[1,j]=.12
    newton.eval_fk(e.model,e.state.joint_q,e.state.joint_qd,e.state)
    v0=e.qd_view[1,j:j+3].cpu().numpy().copy()
    impulse=np.zeros(3)
    for i in range(10):
        src,dst=(e.state,e.nxt) if i%2==0 else (e.nxt,e.state)
        e.solver.step(src,dst,e.control,None,e.sim_dt)
        forces,error,friction=measure(e)
        errors.append(error);shear.append(friction)
        impulse+=forces[1,bodies[0]]*e.sim_dt
    dv=e.qd_view[1,j:j+3].cpu().numpy()-v0
    predicted=mass[0]*(dv+np.array([0,0,G*.01]))
    rel=np.linalg.norm(predicted-impulse)/np.linalg.norm(predicted)
    print('impulse',impulse,predicted,rel)
    checks['slide']=bool(impulse[0]<-1e-5 and rel<.05)
    checks['decode']=max(errors)<1e-5 and max(shear)>1e-6
    if plane:checks['instant']=bool(np.all(np.std(samples,0)/expected<.05) and np.min(samples)>0)
    result=dict(impulse_Ns=impulse.tolist(),momentum_ref_Ns=predicted.tolist(),relative_error=float(rel),instant_std_over_weight=(np.std(samples,0)/expected).tolist(),checks=checks,baseline_drop_mm=baseline,drop_mm=fall,expected_N=expected.tolist(),mean_N=tail.mean(0).tolist(),std_N=tail.std(0).tolist(),error_N=max(errors),tangent_N=max(shear),samples_N=np.array(samples).tolist())
    path=Path('results/morphlab/plane.json' if plane else 'results/morphlab/p0.json');path.parent.mkdir(exist_ok=True,parents=True);path.write_text(json.dumps(result,indent=2)+'\n');print(checks)
    return all(checks.values())

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--plane',action='store_true')
    raise SystemExit(0 if run(parser.parse_args().plane) else 1)
