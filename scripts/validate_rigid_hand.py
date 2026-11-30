#!/usr/bin/env python3
"""Physical contact/load, isolated reset, joint motion and matched timing checks."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from ax50_rigid import HandRuntime
import argparse,json,time
import numpy as np,warp as wp,newton,trimesh
from ax50_visualskin import asset_path

def finite(h):
    return all(np.isfinite(getattr(h.state,n).numpy()).all() for n in ('joint_q','joint_qd','body_q','body_qd'))

def contact(side,region,device,loaded=True):
    z=dict(np.load(asset_path(side)/'display_skin.npz'))
    owner=z['bone_indices'][np.arange(len(z['vertices'])),np.argmax(z['weights'],axis=1)]
    bone=list(z['bone_names']).index(region)
    hull=trimesh.convex.convex_hull(z['vertices'][owner==bone])
    axis=np.argmin(np.ptp(z['vertices'],axis=0))
    align=hull.face_normals[:,axis]
    candidates=np.flatnonzero(align>.8)
    face=candidates[np.argmax(hull.area_faces[candidates])]
    point=hull.triangles_center[face];normal=hull.face_normals[face]
    from scipy.spatial.transform import Rotation
    ref=HandRuntime(side=side,device=device,fixed_skeleton=True)
    actual=ref.state.body_q.numpy()[ref.body_names.index(region)]
    rest=z['rest_body_q'][bone]
    rotation=Rotation.from_quat(actual[3:])*Rotation.from_quat(rest[3:]).inv()
    point=rotation.apply(point-rest[:3])+actual[:3]
    normal=rotation.apply(normal)
    del ref
    position=point+normal*(.005+.0005 if loaded else .1)
    mass=.020
    def prop(b):
        pose=wp.transform(position,wp.quat_identity())
        body=b.add_link(xform=pose,mass=mass,inertia=wp.mat33(np.eye(3)*(0.4*mass*.005**2)),label='load_sphere')
        joint=b.add_joint_prismatic(-1,body,parent_xform=pose,axis=tuple(-normal),limit_lower=-.02,limit_upper=.15,target_ke=0.,target_kd=0.,label='load_rail')
        b.add_articulation([joint],label='load_fixture')
        b.add_shape_sphere(body,radius=.005,cfg=newton.ModelBuilder.ShapeConfig(density=0.,mu=.8),label='load_sphere')
    h=HandRuntime(side=side,device=device,fixed_skeleton=True,gravity=tuple(-normal*9.81 if loaded else [0.,0.,0.]),scene_builder=prop)
    samples=[]
    for _ in range(50):
        h.advance(.01)
        assert finite(h)
        samples.append(float(np.dot(h.tactile()['external_window_mean_force_on_body_N'].sum(axis=0),-normal)))
    measured=float(np.mean(samples[-20:]));expected=mass*9.81 if loaded else 0.
    print('CONTACT_DEBUG',side,region,'point',point,'normal',normal,'ball',h.state.body_q.numpy()[-1], 'force',measured,'count',h.read_contacts()[1],flush=True)
    assert (abs(measured-expected)<.15*expected if loaded else abs(measured)<1e-8),(side,region,measured,expected)
    actual=[n for n,f in zip(h.body_names,h.tactile()['sum_force_magnitudes_N']) if f>1e-5]
    records=h.contact_records();h.reset()
    assert h.tactile()['sum_force_magnitudes_N'].sum()==0
    return dict(side=side,region=region,device=device,loaded=loaded,expected_N=expected,mean_last_200ms_N=measured,actual_contact_bodies=actual,samples_N=samples,contact_points_m=records['point_on_shape0_world_m'].tolist(),particles=h.model.particle_count,total_mass_kg=float(h.model.body_mass.numpy().sum()+h.model.particle_mass.numpy().sum()),passed=True)

def motion(side,device):
    h=HandRuntime(side=side,wrist='six_axis',device=device)
    q0=h.observe()['joint_position'].copy();body0=h.state.body_q.numpy().copy()
    h.advance(.1)
    drift=float(np.max(np.abs(h.observe()['joint_position']-q0)))
    rows=[]
    for i,name in enumerate(h.action_names):
        for direction in (-1,1):
            h.reset()
            q=q0.copy();amp=.002 if i<3 else .12
            q[i]=np.clip(q[i]+direction*amp,h.action_lower[i],h.action_upper[i])
            desired=float(q[i]-q0[i])
            if abs(desired)<1e-7:continue
            h.set_targets(q);h.advance(.3)
            assert finite(h)
            actual=float(h.observe()['joint_position'][i]-q0[i])
            assert actual*desired>0,(name,direction,actual,desired)
            rows.append(dict(joint=name,direction=direction,target_delta=desired,actual_delta=actual))
    h.reset();assert np.max(np.abs(h.state.body_q.numpy()-body0))<1e-6
    return dict(side=side,rest_drift_max_rad_or_m=drift,actions=rows,particles=h.model.particle_count,reset_error=0.,passed=True)

def benchmark(kind,side='left',step_dt=None):
    if kind=='soft':
        from ax50_visualskin import HandRuntime as Runtime
    else:Runtime=HandRuntime
    t=time.perf_counter();h=Runtime(side=side,wrist='six_axis')
    wp.synchronize();build=time.perf_counter()-t
    dt=step_dt or (.000125 if kind=='soft' else .00025)
    h.advance(.05,dt=dt);wp.synchronize()
    times=[]
    for _ in range(3):
        t=time.perf_counter();h.advance(.1,dt=dt);wp.synchronize();times.append(time.perf_counter()-t)
    assert finite(h)
    return dict(kind=kind,build_s=build,dt_s=dt,simulated_s_per_repeat=.1,wall_s=times,median_wall_s=float(np.median(times)),particles=h.model.particle_count,total_mass_kg=float(h.model.body_mass.numpy().sum()+h.model.particle_mass.numpy().sum()),passed=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['contact','motion','benchmark'],default='contact');p.add_argument('--side',default='left');p.add_argument('--device',default='cuda:0');p.add_argument('--region',default='link_2_0');p.add_argument('--no-contact',action='store_true');p.add_argument('--kind',choices=['soft','rigid'],default='rigid');p.add_argument('--dt',type=float);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.mode=='contact':result=contact(a.side,a.region,a.device,not a.no_contact)
    elif a.mode=='motion':result=motion(a.side,a.device)
    else:result=benchmark(a.kind,a.side,a.dt)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
