"""Independent acceptance audit of recorded poses and contact-force samples."""
from common import *
from hold_safety import StoneClearance
import argparse,csv
ap=argparse.ArgumentParser();ap.add_argument('--tag',required=True);args=ap.parse_args()
p=OUT/args.tag;m=json.loads(p.with_name(p.name+'_result.json').read_text());z=np.load(p.with_suffix('.npz'))
rows=list(csv.DictReader(p.with_suffix('.csv').open()));v=lambda key:np.array([float(r[key]) for r in rows]);t=z['time'];phase=z['phase'];idx=[str(n).split('/')[-1] for n in z['body_names']].index('item');poses=z['body_q'][:,idx];c=StoneClearance(ROOT/m['object_xml']);goal=np.array(m['goal_xy_m'])
gap=np.array([c.mm(q) for q in poses]);vertices=R.from_quat(poses[-1,3:]).apply(c.vertices)+poses[-1,:3]
carry=phase=='carry';tail=t>=t[-1]-.99
checks={
 'finite_states':bool(np.isfinite(z['body_q']).all() and np.isfinite(z['joint_q']).all()),
 'all_stages':all(s in phase for s in ['carry','lower','release','retract','settle']),
 'carry_off_table':bool(carry.any() and np.all(gap[carry]>0) and np.all(v('external_support_normal_N')[carry]<.02)),
 'carry_two_fingers':bool(carry.any() and np.all(v('thumb_N')[carry]>.02) and np.all(v('index_N')[carry]>.02)),
 'penetration_gate':bool(np.max(v('max_target_overlap_mm'))<=.8),
 'self_collision_gate':bool(np.max(v('self_contact_peak_N'))<=1),
 'hand_environment_gate':bool(np.max(v('hand_environment_peak_N'))<=1),
 'goal_center':bool(np.linalg.norm(poses[-1,:2]-goal)<.005),
 'full_footprint_inside':bool(np.all(np.abs(vertices[:,:2]-goal)<=.015)),
 'released_last_second':bool(np.all((v('thumb_N')+v('index_N')+v('other_hand_N'))[tail]<.02)),
 'supported_last_second':bool(np.all(v('external_support_normal_N')[tail]>.25)),
 'withdrawn_last_second':bool(np.all(v('withdrawal_mm')[tail]>20)),
 'settled_last_second':bool(np.all(v('item_speed_m_s')[tail]<.003)),
 'completed':m['stop']=='transfer_complete'}
out=dict(tag=args.tag,passed=all(checks.values()),checks=checks,measured_dx_mm=float((poses[-1,0]-poses[0,0])*1000),goal_error_mm=float(np.linalg.norm(poses[-1,:2]-goal)*1000),max_penetration_mm=float(max(v('max_target_overlap_mm'))),max_self_force_N=float(max(v('self_contact_peak_N'))),max_environment_force_N=float(max(v('hand_environment_peak_N'))),carry_duration_s=float(sum(carry)*.01),min_carry_bottom_gap_mm=float(min(gap[carry])) if carry.any() else None,withdrawal_mm=float(v('withdrawal_mm')[-1]),sampling_hz=100,scope='one fixed-case physical run per hand; sampled contacts, not a statistical robustness claim')
p.with_name(p.name+'_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
