"""AX50 rigid skin and solver-contact tactile; no particles or VBD solver."""
import json
import numpy as np
import warp as wp
import newton
from pxr import Usd, UsdPhysics as P
from scipy.spatial.transform import Rotation
import trimesh
from scipy.spatial import cKDTree
from ax50_visualskin import asset_path
from ax50_visualskin.runtime import HandRuntime as SoftHandRuntime

@wp.kernel
def hand_pd(q:wp.array(dtype=float),qd:wp.array(dtype=float),target:wp.array(dtype=float),
            force:wp.array(dtype=float),caps:wp.array(dtype=float),wrist:int):
    i=wp.tid()
    kp=float(4.0);kd=float(.08);cap=caps[i]
    if wrist==1 and i<3:
        kp=3000.;kd=35.;cap=30.
    elif wrist==1 and i<6:
        kp=20.;kd=.5;cap=2.
    force[i]=wp.clamp(kp*(target[i]-q[i])-kd*qd[i],-cap,cap)

@wp.kernel
def accumulate(count:wp.array(dtype=int),s0:wp.array(dtype=int),s1:wp.array(dtype=int),
               bodies:wp.array(dtype=int),forces:wp.array(dtype=wp.spatial_vector),
               nhand:int,total:wp.array(dtype=wp.vec3),load:wp.array(dtype=float),
               active:wp.array(dtype=int)):
    i=wp.tid()
    if i<count[0]:
        a=bodies[s0[i]];b=bodies[s1[i]];f=wp.spatial_top(forces[i]);norm=wp.length(f)
        if norm>1.e-9:
            if a>=0 and a<nhand and (b<0 or b>=nhand):
                wp.atomic_add(total,a,f);wp.atomic_add(load,a,norm);wp.atomic_add(active,a,1)
            if b>=0 and b<nhand and (a<0 or a>=nhand):
                wp.atomic_add(total,b,-f);wp.atomic_add(load,b,norm);wp.atomic_add(active,b,1)

@wp.kernel
def peaks(current:wp.array(dtype=float),peak:wp.array(dtype=float)):
    i=wp.tid();peak[i]=wp.max(current[i],peak[i])

@wp.kernel
def integrate_tactile(total:wp.array(dtype=wp.vec3),load:wp.array(dtype=float),
                     impulse:wp.array(dtype=wp.vec3),load_impulse:wp.array(dtype=float),dt:float):
    i=wp.tid();impulse[i]+=total[i]*dt;load_impulse[i]+=load[i]*dt

def lump_tissue_mass(builder,asset,skin,owner,body_names):
    """Conserve the removed cloth/tet particle mass using rigid lumped inertia."""
    spec=json.loads((asset/'slidingskin.json').read_text())
    rows=[]
    for file,density,vkey,fkey in [('membrane.npz',spec['surface_density_kg_m2'],'surface_rest_vertices_m','surface_faces'),
                                  ('bridges.npz',.35,'vertices','faces'),
                                  ('pads.npz',1000.,'vertices','tets')]:
        z=dict(np.load(asset/file));v=z[vkey];faces=z[fkey];mass=np.zeros(len(v))
        if fkey=='tets':
            tetra=v[faces]
            amount=np.abs(np.linalg.det(tetra[:,1:]-tetra[:,0,None,:]))/6*density
        else:
            tri=v[faces];amount=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)*.5*density
        for k in range(faces.shape[1]):np.add.at(mass,faces[:,k],amount/faces.shape[1])
        rows.append((v,mass))
    vertices=np.concatenate([v for v,m in rows]);mass=np.concatenate([m for v,m in rows])
    assigned=owner[cKDTree(skin['vertices']).query(vertices)[1]]
    for bone in np.unique(assigned):
        mask=assigned==bone;weights=mass[mask];total=float(weights.sum())
        if total<=0:continue
        rest=skin['rest_body_q'][bone]
        points=Rotation.from_quat(rest[3:]).inv().apply(vertices[mask]-rest[:3])
        center=np.average(points,axis=0,weights=weights);d=points-center
        inertia=np.eye(3)*np.sum(weights*np.sum(d*d,axis=1))-(d*weights[:,None]).T@d
        body=body_names.index(str(skin['bone_names'][bone]))
        builder._update_body_mass(body,total,wp.mat33(inertia),wp.vec3(center),wp.quat_identity())
    return float(mass.sum())

class HandRuntime(SoftHandRuntime):
    """Same canonical actions and continuous display skin; physical skin is rigid."""
    physics_backend='rigid_tactile'

    def __init__(self,side='left',wrist='locked',iterations=40,**kwargs):
        super().__init__(side=side,wrist=wrist,iterations=iterations,**kwargs)
        self.variant='rigid_skin'


    def _build(self,iterations,indent,gravity,scene_builder):
        self.asset=asset_path(self.side)
        self.convention=json.loads((self.asset/'joint_convention.json').read_text())['canonical_to_native']
        stage=Usd.Stage.Open(str(self.asset/'hand.usda'));stage.SetEditTarget(stage.GetSessionLayer())
        for prim in list(stage.Traverse()):
            if prim.IsA(P.Joint) and (indent or (self.wrist=='locked' and prim.GetName().startswith(('wrist_','diagnostic_wrist_')))):
                P.FixedJoint.Define(stage,prim.GetPath())
        b=newton.ModelBuilder(gravity=gravity)
        newton.solvers.SolverMuJoCo.register_custom_attributes(b)
        b.add_usd(stage,xform=wp.transform(self.position,self.orientation),collapse_fixed_joints=False,enable_self_collisions=True)
        # USD importer in the pinned Newton version materializes this container.
        from newton._src.sim.builder import _BuilderShapeCollisionFilterPairs
        if isinstance(b._shape_collision_filter_pairs,list):
            pairs=_BuilderShapeCollisionFilterPairs()
            for pair in b._shape_collision_filter_pairs:pairs.append(pair)
            b._shape_collision_filter_pairs=pairs
        self.hand_body_count=b.body_count
        self.body_names=[str(n).rsplit('/',1)[-1] for n in b.body_label]
        self.joint_names=['']*len(b.joint_target_ke)
        for j,label in enumerate(b.joint_label):
            if b.joint_type[j]==newton.JointType.FIXED:continue
            i=b.joint_qd_start[j];self.joint_names[i]=str(label).rsplit('/',1)[-1]
            b.joint_target_mode[i]=newton.JointTargetMode.NONE
            b.joint_target_ke[i]=0.;b.joint_target_kd[i]=0.;b.joint_armature[i]=.00008
        # Replace the entire old exterior, not a second collider over the bone.
        for i in range(b.shape_count):
            b.shape_flags[i]=int(b.shape_flags[i]) & ~int(newton.ShapeFlags.COLLIDE_SHAPES)
        skin=dict(np.load(self.asset/'display_skin.npz'))
        owner=skin['bone_indices'][np.arange(len(skin['vertices'])),np.argmax(skin['weights'],axis=1)]
        self.lumped_skin_mass_kg=lump_tissue_mass(b,self.asset,skin,owner,self.body_names)
        self.skin_shapes=[];self.skin_manifest=[]
        for bone in np.unique(owner):
            name=str(skin['bone_names'][bone]);body=self.body_names.index(name)
            rest=skin['rest_body_q'][bone]
            vertices=Rotation.from_quat(rest[3:]).inv().apply(skin['vertices'][owner==bone]-rest[:3])
            hull=trimesh.convex.convex_hull(vertices)
            mesh=newton.Mesh(vertices=np.asarray(hull.vertices,dtype=np.float32),indices=np.asarray(hull.faces,dtype=np.int32).ravel())
            shape=b.add_shape_mesh(body,mesh=mesh,cfg=newton.ModelBuilder.ShapeConfig(density=0.,mu=.8,ke=20000.,kd=100.),label='rigid_skin/'+name)
            self.skin_shapes.append(shape)
            self.skin_manifest.append(dict(body=name,shape=shape,vertices=len(hull.vertices),volume_m3=float(hull.volume)))
        # These four interfaces are internal to the continuous palm, not opposing skin.
        shape_by_body={item['body']:item['shape'] for item in self.skin_manifest}
        self.internal_palm_pairs=[('link_1_0','link_2_0'),('link_2_0','link_3_0'),
                                  ('link_3_0','link_4_0'),('link_4_0','link_5_0')]
        for a,c in self.internal_palm_pairs:
            b.shape_collision_filter_pairs.append((shape_by_body[a],shape_by_body[c]))
        self.hand_dof_count=len(self.joint_names)
        self.caps=wp.array([.8 if n.startswith('digit_') else 1. for n in self.joint_names],dtype=float,device=self.device)
        self.action_names=[n for n in self.joint_names if n and n!='tissue']
        self.action_indices=np.array([self.joint_names.index(n) for n in self.action_names],dtype=int)
        self.signs=np.array([self.convention[n] for n in self.action_names])
        if hasattr(self,'_add_brush'):self._add_brush(b)
        if scene_builder is not None:scene_builder(b)
        b.request_contact_attributes('force')
        self.model=b.finalize(device=self.device)
        self.body_names_all=[str(n).rsplit('/',1)[-1] for n in self.model.body_label]
        self.state=self.model.state();self.next=self.model.state()
        newton.eval_fk(self.model,self.model.joint_q,self.model.joint_qd,self.state)
        self.control=self.model.control();self.target=wp.clone(self.state.joint_q)
        self._initial_q=self.state.joint_q.numpy().copy()
        lower=self.model.joint_limit_lower.numpy()[self.action_indices]*self.signs
        upper=self.model.joint_limit_upper.numpy()[self.action_indices]*self.signs
        self.action_lower=np.minimum(lower,upper);self.action_upper=np.maximum(lower,upper)
        self.rigid=newton.solvers.SolverMuJoCo(self.model,use_mujoco_cpu=str(self.device)=='cpu',
            use_mujoco_contacts=True,iterations=iterations,nconmax=4096,njmax=8192,integrator='implicitfast')
        capacity=4096 if str(self.device)=='cpu' else max(4096,self.rigid.get_max_contact_count())
        self.collision=newton.CollisionPipeline(self.model,rigid_contact_max=capacity)
        self.contacts=self.collision.contacts();self.rigid_observation=self.contacts
        self.total_force=wp.zeros(self.hand_body_count,dtype=wp.vec3,device=self.device)
        self.current_rigid_load=wp.zeros(self.hand_body_count,device=self.device)
        self.peak_rigid_load=wp.zeros(self.hand_body_count,device=self.device)
        self.active_contacts=wp.zeros(self.hand_body_count,dtype=int,device=self.device)
        self.force_impulse=wp.zeros(self.hand_body_count,dtype=wp.vec3,device=self.device)
        self.load_impulse=wp.zeros(self.hand_body_count,device=self.device)
        self._tactile_window_duration=0.
        self._advance_graph=None
        self.indent=indent

    def step(self,dt=.00025):
        self.state.clear_forces();self.control.joint_f.zero_()
        if self.joint_names:
            wp.launch(hand_pd,len(self.joint_names),inputs=[self.state.joint_q,self.state.joint_qd,self.target,self.control.joint_f,self.caps,int(self.wrist=='six_axis')],device=self.device)
        if hasattr(self,'rigid_passive'):self.rigid_passive(dt)
        self.rigid.step(self.state,self.next,self.control,None,dt)
        self.state,self.next=self.next,self.state
        self._read_cpu_contacts() if str(self.device)=='cpu' else self.rigid.update_contacts(self.contacts,self.state)
        self.total_force.zero_();self.current_rigid_load.zero_();self.active_contacts.zero_()
        c=self.contacts
        wp.launch(accumulate,c.rigid_contact_max,inputs=[c.rigid_contact_count,c.rigid_contact_shape0,c.rigid_contact_shape1,self.model.shape_body,c.force,self.hand_body_count,self.total_force,self.current_rigid_load,self.active_contacts],device=self.device)
        wp.launch(peaks,self.hand_body_count,inputs=[self.current_rigid_load,self.peak_rigid_load],device=self.device)
        wp.launch(integrate_tactile,self.hand_body_count,inputs=[self.total_force,self.current_rigid_load,self.force_impulse,self.load_impulse,dt],device=self.device)
        self._tactile_window_duration+=dt
        self.time+=dt

    def _read_cpu_contacts(self):
        """CPU equivalent of Newton's MuJoCo contact conversion kernel."""
        import mujoco
        c=self.contacts;d=self.rigid.mj_data;m=self.rigid.mj_model;n=d.ncon
        if n>c.rigid_contact_max:raise RuntimeError('Contact capacity exceeded')
        mapping=self.rigid.mjc_geom_to_newton_shape.numpy()[0]
        s0=np.zeros(c.rigid_contact_max,np.int32);s1=s0.copy()
        force=np.zeros((c.rigid_contact_max,6),np.float32)
        p0=np.zeros((c.rigid_contact_max,3),np.float32);p1=p0.copy();normals=p0.copy()
        for i in range(n):
            ct=d.contact[i];frame=ct.frame.reshape(3,3);f=np.zeros(6)
            mujoco.mj_contactForce(m,d,i,f)
            s0[i]=mapping[ct.geom[0]];s1[i]=mapping[ct.geom[1]]
            force[i,:3]=-frame.T@f[:3];force[i,3:]=-frame.T@f[3:]
            normals[i]=frame[0]
            for slot,dest,sign in [(0,p0,-1),(1,p1,1)]:
                body=m.geom_bodyid[ct.geom[slot]]
                point=ct.pos+sign*.5*ct.dist*frame[0]
                dest[i]=d.xmat[body].reshape(3,3).T@(point-d.xpos[body])
        c.rigid_contact_count.assign(np.array([n],np.int32))
        c.rigid_contact_shape0.assign(s0);c.rigid_contact_shape1.assign(s1);c.force.assign(force)
        c.rigid_contact_point0.assign(p0);c.rigid_contact_point1.assign(p1);c.rigid_contact_normal.assign(normals)

    def advance(self,duration=.01,dt=.00025,substep_hook=None):
        count=round(duration/dt)
        if count<1 or abs(count*dt-duration)>1e-9:raise ValueError('duration must be a positive integer multiple of dt')
        self.peak_rigid_load.zero_();self.force_impulse.zero_();self.load_impulse.zero_();self._tactile_window_duration=0.;start=self.time
        # A hook may launch extra kernels after every physics substep (auditing).
        # It must not synchronise the device, otherwise CUDA graph capture fails.
        hook_key=None
        if substep_hook is not None:
            hook_key=(getattr(substep_hook,'__func__',substep_hook),getattr(substep_hook,'__self__',None))
        if str(self.device)=='cpu':
            for _ in range(count):
                self.step(dt)
                if substep_hook is not None:substep_hook()
        else:
            remaining=count
            cached=(self._advance_graph is not None and getattr(self,'_advance_dt',None)==dt
                    and getattr(self,'_advance_hook_key',None)==hook_key)
            if not cached:
                if count<2:
                    self.step(dt)
                    if substep_hook is not None:substep_hook()
                    self.time=start+duration;self._tactile_window_duration=duration
                    return
                self.step(dt)
                if substep_hook is not None:substep_hook()
                self.step(dt)
                if substep_hook is not None:substep_hook()
                remaining-=2
                with wp.ScopedCapture(device=self.device) as cap:
                    self.step(dt)
                    if substep_hook is not None:substep_hook()
                    self.step(dt)
                    if substep_hook is not None:substep_hook()
                self._advance_graph=cap.graph;self._advance_dt=dt;self._advance_hook_key=hook_key
            for _ in range(remaining//2):wp.capture_launch(self._advance_graph)
            if remaining%2:
                self.step(dt)
                if substep_hook is not None:substep_hook()
                self._advance_graph=None
        self.time=start+duration;self._tactile_window_duration=duration

    def rigid_tactile(self):
        return dict(body_names=self.body_names,force_on_body_N=self.total_force.numpy(),
            sum_force_magnitudes_N=self.current_rigid_load.numpy(),
            active_contacts=self.active_contacts.numpy(),
            external_window_peak_sum_force_magnitudes_N=self.peak_rigid_load.numpy(),
            external_window_mean_force_on_body_N=self.force_impulse.numpy()/max(self._tactile_window_duration,1e-20),
            external_window_mean_sum_force_magnitudes_N=self.load_impulse.numpy()/max(self._tactile_window_duration,1e-20),
            window_duration_s=self._tactile_window_duration,
            frame='world',units='N',source='Newton SolverMuJoCo rigid contact force',external_only=True)

    def tactile(self,external_only=True):
        if not external_only:raise ValueError('Use contact_records() for self-contact diagnostics')
        return self.rigid_tactile()

    def contact_records(self):
        c=self.contacts;n=int(c.rigid_contact_count.numpy()[0])
        s0=c.rigid_contact_shape0.numpy()[:n];sb=self.model.shape_body.numpy();body=sb[s0]
        points=c.rigid_contact_point0.numpy()[:n].copy();poses=self.state.body_q.numpy()
        for i,b in enumerate(body):
            if b>=0:points[i]=Rotation.from_quat(poses[b,3:]).apply(points[i])+poses[b,:3]
        return dict(shape0=s0,shape1=c.rigid_contact_shape1.numpy()[:n],
                    point_on_shape0_world_m=points,normal_world=c.rigid_contact_normal.numpy()[:n],
                    force_on_shape0_world_N=c.force.numpy()[:n,:3])

    def observe(self):
        q=self.state.joint_q.numpy();qd=self.state.joint_qd.numpy();t=self.tactile()
        return dict(joint_names=self.action_names,joint_position=q[self.action_indices]*self.signs,
            joint_velocity=qd[self.action_indices]*self.signs,body_names=self.body_names_all,
            body_pose_xyzw=self.state.body_q.numpy(),tactile=t,rigid_tactile=t,
            physics_backend=self.physics_backend,wrist_mode=self.wrist,time_s=self.time)

    def reset(self):
        self.state=self.model.state();self.next=self.model.state()
        self.rigid.reset(self.state);newton.eval_fk(self.model,self.model.joint_q,self.model.joint_qd,self.state)
        self.target.assign(self._initial_q);self.control.joint_f.zero_()
        self.contacts.rigid_contact_count.zero_();self.contacts.force.zero_()
        self.total_force.zero_();self.current_rigid_load.zero_();self.peak_rigid_load.zero_();self.active_contacts.zero_()
        self.time=0.;self._advance_graph=None;self.force_impulse.zero_();self.load_impulse.zero_();self._tactile_window_duration=0.

    def read_contacts(self,dt=None):
        return self.contacts,int(self.contacts.rigid_contact_count.numpy()[0])
