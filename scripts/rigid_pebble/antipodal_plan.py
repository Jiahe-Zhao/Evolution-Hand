"""Plan opposing anatomical finger-pad contacts on fixed stone surface patches."""
from common import *
from scipy.spatial import ConvexHull
from scipy.optimize import least_squares
from pxr import Usd,UsdGeom
class PinchPlanner:
 def __init__(self,h,q,strategy='front_edge',height_offset_mm=0.,horizontal_press=False,center_mode="bbox"):
  self.center_mode=center_mode;self.strategy=strategy;self.height_offset_mm=height_offset_mm;self.horizontal_press=horizontal_press
  self.h=h;self.m,self.d=native_fk(h,q);m=self.m;d=self.d
  self.seed=q[h.action_indices]*h.signs
  self.addr=np.array([m.jnt_qposadr[next(j for j in range(m.njnt) if m.joint(j).name.endswith('_Joints_'+n))] for n in h.action_names])
  mapping=h.rigid.mjc_geom_to_newton_shape.numpy()[0]
  self.sg=int(np.flatnonzero(mapping==next(i for i,n in enumerate(h.model.shape_label) if str(n).rsplit('/',1)[-1]=='stone0'))[0])
  self.skins={row['body']:int(np.flatnonzero(mapping==row['shape'])[0]) for row in h.skin_manifest}
  self.names=['link_1_2','link_2_3'];self.fg=[self.skins[n] for n in self.names]
  self.fb=[int(m.geom_bodyid[g]) for g in self.fg];self.nb=[h.body_names.index(n) for n in self.names]
  self.stage=Usd.Stage.Open(str(h.asset/'hand.usda'))
  self.pad=[];self.normal=[];self.length=[];self.pad_hulls=[]
  for name,g,b in zip(self.names,self.fg,self.fb):
   prim=self.stage.GetPrimAtPath('/ax50_'+h.side+'/Geometry/'+name)
   tip=next(p for p in prim.GetChildren() if p.GetName().startswith('tip_'))
   length=float(tip.GetAttribute('xformOp:translate').Get()[2])
   dorsal=[]
   for ch in prim.GetChildren():
    if ch.GetName().startswith('dorsal_') and ch.IsA(UsdGeom.Mesh):dorsal.extend(np.asarray(UsdGeom.Mesh(ch).GetPointsAttr().Get()))
   if not dorsal:
    # Index has continuous pads; neighboring finger shares its local flexion frame.
    neighbor=self.stage.GetPrimAtPath("/ax50_"+h.side+"/Geometry/link_3_3")
    for ch in neighbor.GetChildren():
     if ch.GetName().startswith("dorsal_") and ch.IsA(UsdGeom.Mesh):dorsal.extend(np.asarray(UsdGeom.Mesh(ch).GetPointsAttr().Get()))
   side=-np.sign(np.mean(dorsal,axis=0)[1])
   self.normal.append(np.array([0.,side,0.]));self.length.append(length)
   v=self.geom_vertices(g);v=(v-d.xpos[b])@d.xmat[b].reshape(3,3)
   hull=ConvexHull(v);self.pad_hulls.append(hull.equations);origin=np.array([0.,0.,length*.55]);direction=np.array([0.,side,0.])
   ts=-(hull.equations[:,:3]@origin+hull.equations[:,3])/(hull.equations[:,:3]@direction+1e-30)
   pick=(hull.equations[:,:3]@direction)>1e-8
   self.pad.append(origin+direction*min(ts[pick]))
  self.pad=np.array(self.pad);self.normal=np.array(self.normal)
  tray=int(np.flatnonzero(mapping==next(i for i,n in enumerate(h.model.shape_label) if str(n).rsplit('/',1)[-1]=='tray'))[0])
  # Mirror existing physics exclusions; add constraints, never disable collisions.
  excluded={tuple(sorted(pair)) for pair in h.model.shape_collision_filter_pairs}
  rows=h.skin_manifest;self.self_clear_pairs=[];self.self_clear_names=[]
  for i,left in enumerate(rows):
   for right in rows[i+1:]:
    if tuple(sorted((left['shape'],right['shape']))) in excluded:continue
    x,y=self.skins[left['body']],self.skins[right['body']]
    bx,by=int(m.geom_bodyid[x]),int(m.geom_bodyid[y]);wx,wy=int(m.body_weldid[bx]),int(m.body_weldid[by])
    if wx==wy:continue
    if not (m.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)):
     if int(m.body_weldid[m.body_parentid[wx]])==wy or int(m.body_weldid[m.body_parentid[wy]])==wx:continue
    if not ((m.geom_contype[x]&m.geom_conaffinity[y]) or (m.geom_contype[y]&m.geom_conaffinity[x])):continue
    self.self_clear_pairs.append((x,y));self.self_clear_names.append((left['body'],right['body']))
  self.clear_pairs=self.self_clear_pairs+[(g,tray) for g in self.skins.values()]
  self.finger_names=['thumb_sweep','arch_1','thumb_axial','digit_1_flex_1','digit_1_flex_2','arch_2','digit_2_flex_1','digit_2_flex_2','digit_2_flex_3']
  self.finger=np.array([h.action_names.index(n) for n in self.finger_names])
  self.selected=np.r_[np.arange(6),self.finger]
  self.lo=h.action_lower[self.selected].copy();self.hi=h.action_upper[self.selected].copy()
  self.lo[:3]=np.maximum(self.lo[:3],self.seed[:3]-(.07 if strategy=='front_edge' else .10));self.hi[:3]=np.minimum(self.hi[:3],self.seed[:3]+(.07 if strategy=='front_edge' else .10))
  self.lo[3:6]=np.maximum(self.lo[3:6],self.seed[3:6]-(1.4 if strategy=='front_edge' else 2.8));self.hi[3:6]=np.minimum(self.hi[3:6],self.seed[3:6]+(1.4 if strategy=='front_edge' else 2.8))
  self.stone_body=int(m.geom_bodyid[self.sg])
 def geom_vertices(self,g):
  m,d=self.m,self.d;mesh=m.geom_dataid[g]
  v=m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh]+m.mesh_vertnum[mesh]]
  return v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
 def forward(self,q):
  self.d.qpos[self.addr]=q*self.h.signs;mujoco.mj_forward(self.m,self.d)
  points=np.array([self.d.xpos[b]+self.d.xmat[b].reshape(3,3)@p for b,p in zip(self.fb,self.pad)])
  normals=np.array([self.d.xmat[b].reshape(3,3)@n for b,n in zip(self.fb,self.normal)])
  return points,normals
 def gaps(self):
  return np.array([mujoco.mj_geomDistance(self.m,self.d,x,y,.005,np.zeros(6)) for x,y in self.clear_pairs])
 def stone_gaps(self):
  return np.array([mujoco.mj_geomDistance(self.m,self.d,g,self.sg,.1,np.zeros(6)) for g in self.fg])
 def set_pad(self,parameters):
  points=[];normals=[]
  for k,(angle,z) in enumerate(zip(parameters[:2],parameters[2:])):
   sign=self.normal[k,1]/abs(self.normal[k,1])
   ray=np.array([np.sin(angle),sign*np.cos(angle),0.]);origin=np.array([0.,0.,z]);eq=self.pad_hulls[k]
   den=eq[:,:3]@ray;ts=np.where(den>1e-8,-(eq[:,:3]@origin+eq[:,3])/np.maximum(den,1e-30),np.inf)
   points.append(origin+min(ts)*ray);normals.append(ray)
  self.pad=np.array(points);self.normal=np.array(normals)
 def plan(self):
  v=self.geom_vertices(self.sg);hull=ConvexHull(v);center=(v.max(0)+v.min(0))/2;center[2]+=0. if self.strategy=='front_edge' else .0015
  if self.center_mode=="com":center=self.d.xipos[self.stone_body].copy()
  center[2]+=self.height_offset_mm/1000
  candidates=[];best=None
  for trial_no,angle in enumerate(([115,105,125] if self.horizontal_press else [90,65,115,90,65,115,90,65,115])):
   direction=np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle)),0.])
   if self.h.side=='right':direction=S@direction
   patch=[];norm=[]
   for sign in [-1,1]:
    ray=sign*direction;den=hull.equations[:,:3]@ray
    ts=np.where(den>1e-9,-(hull.equations[:,:3]@center+hull.equations[:,3])/np.maximum(den,1e-30),np.inf)
    k=int(np.argmin(ts));patch.append(center+ts[k]*ray);norm.append(ray if self.horizontal_press else hull.equations[k,:3])
   patch=np.array(patch);norm=np.array(norm);desired=patch+.0008*norm
   def residual(x):
    q=self.seed.copy();q[self.selected]=x[:len(self.selected)];self.set_pad(x[len(self.selected):]);p,n=self.forward(q)
    reg=(q[self.selected]-self.seed[self.selected])*np.r_[np.full(3,.04),np.full(3,.0002),np.full(9,.00005)]
    return np.r_[(8 if self.horizontal_press else 5)*(p-desired).ravel(),.025*(n+norm).ravel(),([] if self.strategy=='front_edge' else .02*np.array([self.d.xmat[b].reshape(3,3)[2,2] for b in self.fb])),20*np.minimum(self.gaps()-.0005,0),5*(self.stone_gaps()-.0008),reg]
   initial=self.seed.copy()
   if not self.horizontal_press:initial[self.h.action_names.index('thumb_axial')]=[-1.4,0.,1.2][trial_no//3]
   if not self.horizontal_press:initial[self.h.action_names.index('digit_1_flex_1')]=[.05,.4,.8][trial_no//3]
   result=least_squares(residual,np.r_[np.clip(initial[self.selected],self.lo+1e-8,self.hi-1e-8),0.,0.,np.array(self.length)*.55],bounds=(np.r_[self.lo,([-0.85,-0.85] if self.horizontal_press else [-.6,-.6]),np.array(self.length)*.35],np.r_[self.hi,([0.85,0.85] if self.horizontal_press else [.6,.6]),np.array(self.length)*(.9 if self.strategy=='front_edge' else .8)]),diff_step=1e-4,max_nfev=450,gtol=1e-8,xtol=1e-9,ftol=1e-9,x_scale='jac')
   q=self.seed.copy();q[self.selected]=result.x[:len(self.selected)];self.set_pad(result.x[len(self.selected):]);p,n=self.forward(q)
   err=float(np.max(np.linalg.norm(p-desired,axis=1)));cos=np.sum(n*-norm,axis=1);gap=float(min(self.gaps()))
   row=dict(axial_vertical_components=[float(self.d.xmat[b].reshape(3,3)[2,2]) for b in self.fb],trial_no=trial_no,angle=angle,pad_parameters=result.x[len(self.selected):].tolist(),pad_error_mm=err*1000,pad_alignment_cos=cos.tolist(),clearance_mm=gap*1000,stone_gap_mm=(self.stone_gaps()*1000).tolist(),optimizer_success=bool(result.success))
   score=err+max(0.,.0003-gap)*10+.005*max(0.,.9-min(cos))
   candidates.append(row);print('CANDIDATE',json.dumps(row),flush=True)
   if best is None or score<best[0]:best=(score,q.copy(),patch.copy(),norm.copy(),row,self.pad.copy(),self.normal.copy())
   if err<.0003 and min(cos)>.95 and gap>.0003:break
  _,q,patch,norm,row,self.pad,self.normal=best;self.forward(q)
  # Return contacts in stone-body coordinates for mirrored, live pose tracking.
  b=self.stone_body;r=self.d.xmat[b].reshape(3,3);pos=self.d.xpos[b]
  return dict(center_mode=self.center_mode,grasp_line_center_world_m=center.tolist(),stone_com_world_m=self.d.xipos[self.stone_body].tolist(),stone_com_body_m=self.m.body_ipos[self.stone_body].tolist(),height_offset_mm=self.height_offset_mm,horizontal_press=self.horizontal_press,strategy=self.strategy,q=q.tolist(),patch_local=((patch-pos)@r).tolist(),normal_local=(norm@r).tolist(),pad_local=self.pad.tolist(),pad_normal_local=self.normal.tolist(),pad_length_m=self.length,candidates=candidates,chosen=row,feasible=bool(row['pad_error_mm']<.8 and min(row['pad_alignment_cos'])>.95 and min(row['stone_gap_mm'])>0 and row['clearance_mm']>.2))
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--side',default='left');ap.add_argument('--strategy',choices=['front_edge','horizontal'],default='front_edge');a=ap.parse_args()
 h,_,_=build(a.side);source=np.load(ASSETS/'recorded_rigid_motion.npz');q=remap_q(h,source['initial_q']);initialize(h,q)
 planner=PinchPlanner(h,q,strategy=a.strategy);result=planner.plan();(OUT/(a.side+'_antipodal_plan.json')).write_text(json.dumps(result,indent=2));print('PLAN',json.dumps(result),flush=True)
