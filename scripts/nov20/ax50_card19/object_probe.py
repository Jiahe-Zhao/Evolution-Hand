"""Pure-object idle probe for AX50 RigidTactile Scene 19 (5-card stack)."""
import json
import time
import numpy as np
from card_runtime import (
    OUT_DIR, CX, CY, TABLE_Z, create_card_hand, card_poses, card_contacts, evaluate_card19
)


def run_idle_probe(duration_s=2.0, dt=1.0 / 240.0):
    t0 = time.time()
    # Park hand far away above the table
    h = create_card_hand(
        position=(CX - 0.15, CY - 0.15, TABLE_Z + 0.35),
        orientation=(0.0, 0.0, 0.0, 1.0),
        device='cuda:0',
        mu_card=0.23,
        mu_table=0.72,
        mu_hand=0.95,
        tag='idle',
    )
    print('live_mu_info:', json.dumps(h.live_mu_info, indent=2), flush=True)

    init = card_poses(h)
    steps = int(round(duration_s / dt))
    times, poses_seq, top_c, other_c, edge_c = [], [], [], [], []
    q_hold = h.state.joint_q.numpy().copy()

    for k in range(steps):
        for _ in range(4): h.step(dt=dt/4.0)
        t = (k + 1) * dt
        times.append(t)
        poses_seq.append(card_poses(h))
        cc = card_contacts(h)
        top_c.append(cc['top_contacts'])
        other_c.append(cc['other_contacts'])
        edge_c.append(cc['edge_contacts'])

    res = evaluate_card19(times, poses_seq, init, top_c, other_c, edge_c)
    res['wall_s'] = round(time.time() - t0, 2)
    res['live_mu_info'] = h.live_mu_info
    res['init_z_mm'] = (init[:, 2] * 1000.0).tolist()
    res['end_z_mm'] = (poses_seq[-1][:, 2] * 1000.0).tolist()
    res['idle_ok'] = bool(res['finite'] and max(res['max_com_mm']) <= 0.5 and max(res['max_corner_mm']) <= 0.8)

    out_json = OUT_DIR / 'object_probe.json'
    out_json.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == '__main__':
    run_idle_probe()
