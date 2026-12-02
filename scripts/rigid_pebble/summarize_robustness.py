"""Post-run outcome and input audit for fixed small perturbations."""
from pathlib import Path
import json,csv,argparse
import numpy as np
from scipy.spatial.transform import Rotation as R
ap=argparse.ArgumentParser();ap.add_argument('--label-prefix',default='robust');ap.add_argument('--evidence-name',default='robustness_20261201');args=ap.parse_args()
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/rigid_pebble_1130';EV=ROOT/'docs/evidence/rigid_pebble'/args.evidence_name
m=json.loads((EV/'manifest.json').read_text());by={(r['side'],r['case']):r for r in m['results']};details=[]
for result in m['results']:
 side,name=result['side'],result['case'];tag=f'{side}_antipodal_10mm_grip0.75_{args.label_prefix}_{name}_10s'
 meta=json.loads((OUT/(tag+'_result.json')).read_text());a=list(csv.DictReader((OUT/(tag+'.csv')).open()));base=by[(side,'nominal')];p=np.array(meta['initial_object_pose_xyzw']);p0=np.array(base['initial_object_pose_xyzw']);delta=(p[:3]-p0[:3])*1000;yaw=(R.from_quat(p[3:])*R.from_quat(p0[3:]).inv()).as_rotvec()[2]*180/np.pi
 mirror=1 if side=='left' else -1;expected=np.array([meta['initial_stone_offset_canonical_mm'][0],mirror*meta['initial_stone_offset_canonical_mm'][1],0.]);expected_yaw=mirror*meta['initial_stone_yaw_canonical_deg']
 row={k:result.get(k) for k in ['side','case','passed','stop','max_stationary_hold_s','max_target_overlap_mm','freeze_actual_clearance_mm','finite_states']}
 row.update(planner_self_pair_count=meta.get('planner_self_pair_count'),min_planned_gap_mm=min(float(v['planned_min_gap_mm']) for v in a) if 'planned_min_gap_mm' in a[0] else None,actual_offset_mm=delta.tolist(),actual_yaw_deg=float(yaw),perturbation_verified=bool(np.allclose(delta,expected,atol=1e-4) and abs(yaw-expected_yaw)<1e-4),final_support_N=float(a[-1]['external_support_normal_N']),final_clearance_mm=float(a[-1]['bottom_clearance_mm']),final_current_hold_s=float(a[-1]['stationary_held_s']),max_self_contact_N=meta['max_self_contact_N'],max_bottom_clearance_mm=meta['max_bottom_clearance_mm'])
 peak=max(a,key=lambda v:float(v['self_contact_peak_N']));row['peak_self_pair']=peak['self_contact_pair'];row['peak_self_time_s']=float(peak['time_s'])
 if row['passed']:row['classification']='passed_10s'
 elif meta['max_self_contact_N']>1:row['classification']='self_contact_stop'
 elif meta['max_target_overlap_mm']>.8:row['classification']='penetration_stop'
 elif meta['wrist_freeze_time_s'] is None:row['classification']='clearance_gate_not_reached'
 elif float(a[-1]['stationary_held_s'])>0:row['classification']='still_holding_at_timeout'
 else:row['classification']='hold_lost'
 details.append(row)
(EV/'audit.json').write_text(json.dumps(details,indent=2)+'\n')
lines=['# 左右手小扰动重复验证（2026-12-01）','','使用已验证的 clearance_depth_v1 与 elliptic100；原手型、50 g 石子、mu=0.9、0.75 N 目标夹力、0.8 mm 穿透门槛不变。每手 5 组：原姿态，加 x=±0.5 mm 与 yaw=±3°，以及 y=±0.5 mm 与 yaw=∓3°。右手的 y 和 yaw 按镜像取反；全部实际初态都独立核验，不只记录请求参数。位置和朝向同时扰动，不能据结果分离两者各自影响。','','每组一次独立启动，两个进程并行；这 10 个固定测试点不是随机总体成功率。进入下一阶段的预定门槛为 10/10 通过 10 s，然后自动运行左右手 30 s。','','| 手 | 工况 | 通过 | 最长停腕持握(s) | 最大穿透(mm) | 分类 |','|---|---|---|---:|---:|---|']
for r in details:lines.append(f"| {r['side']} | {r['case']} | {r['passed']} | {r['max_stationary_hold_s']:.2f} | {r['max_target_overlap_mm']:.4f} | {r['classification']} |")
lines+=['',f"完成 {len(details)} 组，通过 {sum(r['passed'] for r in details)} 组。长程阶段：{m.get('long_stage','see manifest long_results')}。",'','## 排查记录','', 'xp 表示 x+0.5 mm/yaw+3°，xm 为相反；yp 表示 y+0.5 mm/yaw−3°，ym 为相反。完整轨迹、初态核验、终帧外部支撑和接触保护分类见同目录 audit.json、manifest.json、逐组 CSV/result.json。','', '曾根据右 xp 最长持握 8.85 s 和总时限错误猜测其被截断；随后核对停腕与终帧更正：4.35 s 停腕、24.07 s 结束，终帧当前持握为零且外部支撑约 0.362 N，是失去持握而非观察时间不足。原猜测不作为实验结论。','', '左 xp 在 0.07 s 因 link_3_0 与 link_1_0 的自接触约 2.34 N 停止，彼时尚未建立双指夹持，石子穿透仅约 0.024 mm；不能将此类失败都归因于摩擦。现有 IK 碰撞距离约束没有覆盖这一掌骨对，实际物理保护正常触发。下一步应先补全追踪路径的相关自碰撞约束，再考虑更长持握或后续任务，不能绕过保护。']
if args.label_prefix != 'robust':
 lines[0]='# 规划避碰补全后的扰动回归（2026-12-02）'
 lines=lines[:lines.index('## 排查记录')]+['## 本次记录','', '本次采用自动生成的完整手内碰撞对和中间姿态检查；不修改物理碰撞过滤。详细改动和历史失败目标验证见 docs/AX50_PLANNER_COLLISION_PAIRS_20261202.md。分类根据终局和实际接触数据生成，不能把最长持握时间直接当成截止时仍在持握。']
(EV/'README.md').write_text('\n'.join(lines)+'\n');print(json.dumps(details,indent=2))
