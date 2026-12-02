"""Physical rigid AX50 latch trial, with saved actual contacts and stop guards."""
from pathlib import Path
import sys,json,csv,argparse
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from portable_runtime import bootstrap
bootstrap()
import numpy as np,newton
from scipy.spatial.transform import Rotation as R
from ax50_rigid.scenes import create
ap=argparse.ArgumentParser();ap.add_argument('--side',default='left',choices=['left','right']);ap.add_argument('--mode',default='hand',choices=['hand','direct']);ap.add_argument('--label',default='v1');ap.add_argument('--slow',type=float,default=2.);a=ap.parse_args();mode=a.mode
OUT=ROOT/'outputs/rigid_latch16';OUT.mkdir(exist_ok=True);tag=a.side+'_'+mode+'_'+a.label
R_MOUNT=np.array([[-1.,0,0],[0,0,1.],[0,1.,0]])
INIT_TIP=np.array([-.128,.001,.130]);MOUNT=INIT_TIP-np.array([-.1111,-.0277,0])
h=create('16',side=a.side,wrist='six_axis',position=MOUNT,orientation=R.from_matrix(R_MOUNT).as_quat(),iterations=50)
idx_tip_body=h.body_names.index('link_2_3')
# Move the mount to match the same neutral fingertip reference on both sides.
correction=INIT_TIP-h.state.body_q.numpy()[idx_tip_body,:3]
if np.linalg.norm(correction)>1e-5:
 h=create('16',side=a.side,wrist='six_axis',position=MOUNT+correction,orientation=R.from_matrix(R_MOUNT).as_quat(),iterations=50)
init_tip_actual=h.state.body_q.numpy()[idx_tip_body,:3].copy()
q0=h.state.joint_q.numpy().copy();temporary=h.model.state();B=[]
for k in range(3):
 q=q0.copy();q[h.action_indices[k]]+=.001*h.signs[k];temporary.joint_q.assign(q);newton.eval_fk(h.model,temporary.joint_q,temporary.joint_qd,temporary);B.append((temporary.body_q.numpy()[idx_tip_body,:3]-init_tip_actual)/.001)
B=np.array(B).T
n_dof=len(h.action_names);preshape=np.zeros(n_dof)
# Names and canonical signs are the shared interface; no object coordinates are driven.
for digit in (3,4,5):
 for joint,value in enumerate((.45,.45,.25),1):preshape[h.action_names.index(f'digit_{digit}_flex_{joint}')]=value
def smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)

# Build waypoints (time_s, world_tip_pos, phase)
if mode == 'hand':
    pts = [
        (0.00, init_tip_actual, 'preshape'),
        (0.40, init_tip_actual, 'approach_bolt'),
        (0.80, np.array([-0.167, 0.020, 0.112]), 'lower_to_bolt'),
        (1.10, np.array([-0.167, 0.020, 0.094]), 'push_bolt'),
        (1.65, np.array([-0.167, 0.036, 0.094]), 'retract_bolt'),
        (1.95, np.array([-0.133, 0.036, 0.096]), 'move_to_pull'),
        (2.25, np.array([-0.133, -0.002, 0.091]), 'enter_pull'),
        (2.55, np.array([-0.153, -0.002, 0.092]), 'pull_lid'),
    ]
    t0 = 2.55
    for k, ang in enumerate(np.linspace(0.0, 78.0, 11)):
        if k == 0:
            continue
        th = np.deg2rad(ang)
        pos = np.array([
            -0.202 + 0.049 * np.cos(th) - 0.019 * np.sin(th),
            -0.002,
            0.078 + 0.049 * np.sin(th) + 0.020 * np.cos(th),
        ])
        pts.append((t0 + 0.145 * k, pos, 'pull_lid'))
    total_time = 4.10
else:
    pts = [
        (0.00, init_tip_actual, 'preshape'),
        (0.40, init_tip_actual, 'move_to_pull'),
        (0.90, np.array([-0.133, -0.002, 0.091]), 'enter_pull'),
        (1.30, np.array([-0.153, -0.002, 0.092]), 'pull_lid'),
    ]
    t0 = 1.30
    for k, ang in enumerate(np.linspace(0.0, 22.0, 6)):
        if k == 0:
            continue
        th = np.deg2rad(ang)
        pos = np.array([
            -0.202 + 0.049 * np.cos(th) - 0.019 * np.sin(th),
            -0.002,
            0.078 + 0.049 * np.sin(th) + 0.020 * np.cos(th),
        ])
        pts.append((t0 + 0.15 * k, pos, 'pull_lid'))
    total_time = 2.15

sb=h.model.shape_body.numpy();labels=[str(n).rsplit('/',1)[-1] for n in h.model.shape_label]
rows=[];frames=[];qs=[];contact_frames=[];stop='completed';hold_target=None;hold_started=None;n_steps=int(round(total_time*a.slow/.01))
for step_i in range(n_steps):
    t = step_i * 0.01 / a.slow
    target = preshape.copy()
    if t < 0.40:
        target *= smooth(t / 0.40)
        dst = init_tip_actual
        phase = 'preshape'
    else:
        dst = pts[-1][1]
        phase = pts[-1][2]
        for (ta, pa, ph), (tb, pb, _) in zip(pts, pts[1:]):
            if ta <= t <= tb:
                u = smooth((t - ta) / max(tb - ta, 1e-6))
                dst = pa + (pb - pa) * u
                phase = ph
                break
    d_world = dst - init_tip_actual
    target[0:3] = np.linalg.solve(B,d_world)

    if mode == 'hand' and t >= 2.55:
        u_hook = smooth((t - 2.55) / 1.45)
        target[h.action_names.index('digit_2_flex_1')] = 0.70 * u_hook
        target[h.action_names.index('digit_2_flex_2')] = 0.55 * u_hook
        target[h.action_names.index('digit_2_flex_3')] = 0.40 * u_hook
        d_world = d_world + np.array([-0.062 * u_hook, 0.0, -0.018 * u_hook])
        target[0:3] = np.linalg.solve(B,d_world)
    if hold_target is not None:target=hold_target.copy();phase='open_hold' if mode=='hand' else 'locked_pull_hold'
    h.set_targets(target)
    h.advance(.01,dt=.00025)
    q=h.state.joint_q.numpy();bq=h.state.body_q.numpy();finite=bool(np.isfinite(q).all() and np.isfinite(bq).all() and np.isfinite(h.state.joint_qd.numpy()).all())
    if not finite:stop='nonfinite';break
    bolt=float(q[h.slide_q]*1000);lid=float(np.rad2deg(q[h.lid_q]));rec=h.contact_records();dist=h.rigid.mjw_data.contact.dist.numpy();depth=0.;self_force=0.;bolt_force=0.;lid_force=0.;lock_force=0.;events=[]
    for j,(s0,s1) in enumerate(zip(rec['shape0'],rec['shape1'])):
        b0,b1=int(sb[s0]),int(sb[s1]);force=rec['force_on_shape0_world_N'][j];mag=float(np.linalg.norm(force));normal=float(abs(np.dot(force,rec['normal_world'][j])))
        if mag<1e-6:continue
        is0=0<=b0<h.hand_body_count;is1=0<=b1<h.hand_body_count
        if is0 or is1:depth=max(depth,max(0.,-float(dist[j]))*1000)
        if is0 and is1:self_force=max(self_force,mag)
        if {labels[s0],labels[s1]}=={'ear','tongue'}:lock_force+=normal
        if not is0 and not is1:
            events.append(dict(point=rec['point_on_shape0_world_m'][j].tolist(),force_on_hand=force.tolist(),hand='mechanism',other=labels[s0]+'|'+labels[s1],normal_N=normal,depth_mm=max(0.,-float(dist[j]))*1000))
        if is0 != is1:
            other=b1 if is0 else b0;hand=b0 if is0 else b1
            if h.body_names[hand] in ('link_2_1','link_2_2','link_2_3'):
                if other==h.bolt_body:bolt_force+=normal
                if other==h.lid_body:lid_force+=normal
            events.append(dict(point=rec['point_on_shape0_world_m'][j].tolist(),force_on_hand=(force if is0 else -force).tolist(),hand=h.body_names[hand],other=labels[s1 if is0 else s0],normal_N=normal,depth_mm=max(0.,-float(dist[j]))*1000))
    if mode=='direct' and hold_target is None and phase=='pull_lid' and lid_force>.2 and lock_force>.01:
        hold_target=target.copy();hold_target[:3]+=np.linalg.solve(B,np.array([0.,0.,-.0002]));hold_started=h.time
    if mode=='hand' and hold_target is None and bolt>8 and lid>=70:
        hold_target=target.copy();hold_started=h.time
    row=dict(time_s=h.time,phase=phase,bolt_mm=bolt,lid_deg=lid,index_bolt_N=bolt_force,index_lid_N=lid_force,ear_tongue_N=lock_force,max_depth_mm=depth,self_peak_N=self_force,tactile_sum_N=float(h.tactile()['external_window_mean_sum_force_magnitudes_N'].sum()))
    rows.append(row);frames.append(bq);qs.append(q);contact_frames.append(events)
    if step_i%50==0:print(tag,json.dumps(row),flush=True)
    if depth>.8:stop='penetration_limit';break
    if self_force>1.:stop='self_contact_limit';break
    if hold_started is not None and h.time-hold_started>=.6:break
if not rows:raise RuntimeError('No finite samples')
unlocked=[r for r in rows if r['bolt_mm']>8];pre=[r for r in rows if not unlocked or r['time_s']<unlocked[0]['time_s']]
completed=stop=='completed'
if mode=='hand':passed=(hold_started is not None and h.time-hold_started>=.6) and completed and bool(unlocked) and max([r['lid_deg'] for r in pre],default=0)<3 and rows[-1]['lid_deg']>60 and max(r['index_bolt_N'] for r in rows)>.01 and max(r['index_lid_N'] for r in rows)>.01
else:passed=(hold_started is not None and h.time-hold_started>=.6) and completed and max(r['bolt_mm'] for r in rows)<1 and max(r['lid_deg'] for r in rows)<3 and max(r['index_lid_N'] for r in rows)>.01 and max(r['ear_tongue_N'] for r in rows)>.01
report=dict(side=a.side,mode=mode,passed=passed,stop=stop,seconds=h.time,max_bolt_mm=max(r['bolt_mm'] for r in rows),max_lid_deg=max(r['lid_deg'] for r in rows),end_lid_deg=rows[-1]['lid_deg'],max_depth_mm=max(r['max_depth_mm'] for r in rows),max_self_N=max(r['self_peak_N'] for r in rows),hold_started_s=hold_started,hold_duration_s=0. if hold_started is None else h.time-hold_started,source='AX50 rigid tactile; object joints passive',object_xml='outputs/nov20/ax50_latch16/latch_clean.xml',wrist_world_jacobian=B.tolist(),slow=a.slow,action_names=h.action_names)
np.savez_compressed(OUT/(tag+'.npz'),time=[r['time_s'] for r in rows],body_q=frames,joint_q=qs,body_names=h.model.body_label,phase=[r['phase'] for r in rows])
with (OUT/(tag+'.csv')).open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
(OUT/(tag+'_contacts.json')).write_text(json.dumps(contact_frames));(OUT/(tag+'_result.json')).write_text(json.dumps(report,indent=2));print('RESULT',json.dumps(report),flush=True)
