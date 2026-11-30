"""Diagnose saved target/actual gaps and live forces without changing the hand."""
from common import *
import argparse
p=argparse.ArgumentParser();p.add_argument('--side',default='left',choices=['left','right']);p.add_argument('--mode',default='retarget');a=p.parse_args()
h,_,_=build(a.side);tag=f'{a.side}_{a.mode}_2.5mm';z=np.load(OUT/(tag+'.npz'))
mapping=h.rigid.mjc_geom_to_newton_shape.numpy()[0]
geoms={r['body']:int(np.flatnonzero(mapping==r['shape'])[0]) for r in h.skin_manifest}
def scene_geom(name):
 sh=next(i for i,n in enumerate(h.model.shape_label) if str(n).rsplit('/',1)[-1]==name)
 return int(np.flatnonzero(mapping==sh)[0])
pairs={'thumb_stone':(geoms['link_1_2'],scene_geom('stone0')),'index_stone':(geoms['link_2_3'],scene_geom('stone0')),'thumb_index_self':(geoms['link_1_1'],geoms['link_2_0']),'thumb_tray':(geoms['link_1_2'],scene_geom('tray'))}
report={'side':a.side,'source':tag,'snapshots':[]}
for i in [min(119,len(z['time'])-1),len(z['time'])-1]:
 row={'time_s':float(z['time'][i])}
 for kind in ['actual','target']:
  q=z['joint_q'][i].copy()
  if kind=='target':q[h.action_indices]=z['target'][i]*h.signs
  m,d=native_fk(h,q)
  row[kind+'_gap_mm']={n:float(mujoco.mj_geomDistance(m,d,x,y,.2,np.zeros(6))*1000) for n,(x,y) in pairs.items()}
  if kind=='actual':
   errs=[]
   for bi,name in enumerate(h.body_names):
    matches=[j for j in range(m.nbody) if m.body(j).name.endswith('_'+name)]
    if len(matches)==1:errs.append(np.linalg.norm(d.xpos[matches[0]]-z['body_q'][i,bi,:3]))
   row['max_native_vs_recorded_body_position_error_m']=float(max(errs))
 row['joint_error_deg']={n:float((z['joint_q'][i,h.action_indices[k]]*h.signs[k]-z['target'][i,k])*180/np.pi) for k,n in enumerate(h.action_names) if n in ['arch_1','arch_2','thumb_sweep']}
 report['snapshots'].append(row)
caps=h.caps.numpy()
for k,n in enumerate(h.action_names):
 if n in ['thumb_sweep','arch_1','thumb_axial','digit_1_flex_1','digit_1_flex_2']:caps[h.action_indices[k]]=.2
 if n in ['arch_2','digit_2_flex_1','digit_2_flex_2','digit_2_flex_3']:caps[h.action_indices[k]]=.1
h.caps.assign(caps)
initialize(h,z['joint_q'][-1]);h.set_targets(z['target'][-1]);h.advance(.2)
rec=h.contact_records();loads=[]
for i,(s0,s1) in enumerate(zip(rec['shape0'],rec['shape1'])):
 force=float(np.linalg.norm(rec['force_on_shape0_world_N'][i]))
 if force>.01:loads.append({'shape0':str(h.model.shape_label[s0]),'shape1':str(h.model.shape_label[s1]),'force_N':force})
report['live_contacts_after_0_2s']=sorted(loads,key=lambda row:-row['force_N'])
report['live_applied_joint_force']=h.control.joint_f.numpy().tolist()
report['live_constraint_joint_force']=h.rigid.mjw_data.qfrc_constraint.numpy().tolist()
report['scope']='CPU distance audit; forces from actual Newton GPU replay; initial velocities zero'
(OUT/(tag+'_diagnosis.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)

