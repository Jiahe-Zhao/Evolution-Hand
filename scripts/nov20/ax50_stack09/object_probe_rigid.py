"""Pure-object GPU probes for Scene 09 (face / edge / miss)."""
import json
import numpy as np
from stack_rigid_runtime import create_stack_hand, read_stack_state, OUT_DIR, LOWER_INIT

configs = {
    'face': (LOWER_INIT + np.array([0.0, 0.0, 0.0155]), [0.0, 0.0, 0.15]),
    'edge': (LOWER_INIT + np.array([0.0, 0.0, 0.0180]), [1.5708, 0.0, 0.15]),
    'miss': (LOWER_INIT + np.array([0.028, 0.0, 0.0155]), [0.0, 0.0, 0.15]),
}
results = {}
for name, (pos, eul) in configs.items():
    h = create_stack_hand(position=[-0.093, 0.003, 0.35], orientation=[0, 0, 0, 1], device='cuda:0', upper_pos=pos, upper_euler=eul)
    streak = 0.0
    max_streak = 0.0
    for _ in range(200):  # 2.0 s
        h.advance(0.01)
        st = read_stack_state(h)
        if st['qualified']:
            streak += 0.01
            max_streak = max(max_streak, streak)
        else:
            streak = 0.0
    results[name] = dict(
        stable_s=round(streak, 3),
        max_streak_s=round(max_streak, 3),
        end_tilt_deg=round(st['tilt_deg'], 3),
        end_rel_dz_mm=round(st['rel_dz_mm'], 3),
        end_rel_xy_mm=round(st['rel_xy_mm'], 3),
        end_ul_N=round(st['f_ul'], 4),
    )
    print(name, results[name], flush=True)

assert results['face']['stable_s'] >= 1.0 and results['edge']['stable_s'] == 0.0 and results['miss']['stable_s'] == 0.0
(OUT_DIR / 'object_probe_rigid.json').write_text(json.dumps(results, indent=2) + '\n')
print('ALL 3 PROBES PASSED!', flush=True)
