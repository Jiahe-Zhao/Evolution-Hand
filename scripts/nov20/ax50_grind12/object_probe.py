"""Pure-object GPU settle probe for Scene 12 grinding stone on shallow concave bed."""
import json
import numpy as np
from grind_runtime import create_grind_hand, read_stone_metrics, OUT_DIR

# Park hand high above so it never touches the stone
h = create_grind_hand(position=[-0.093, 0.003, 0.35], orientation=[0, 0, 0, 1], device='cuda:0')
mass_g = float(h.model.body_mass.numpy()[h.stone_body] * 1000.0)
for _ in range(50):
    h.advance(0.01)
m = read_stone_metrics(h)
# Check live stone-bed contact friction
rec = h.contact_records()
live_mu = sorted(set(
    round(float(h.rigid.mjw_data.contact.friction.numpy().reshape(-1, 5)[j, 0]), 4)
    for j in range(len(rec['shape0']))
    if (int(rec['shape0'][j]) in h.sole_shapes and int(rec['shape1'][j]) in h.bed_shapes)
    or (int(rec['shape1'][j]) in h.sole_shapes and int(rec['shape0'][j]) in h.bed_shapes)
))
out = dict(
    stone_mass_g=round(mass_g, 2),
    weight_N=round(mass_g * 9.81e-3, 4),
    total_N=round(m['total_N'], 4),
    fore_N=round(m['fore_N'], 4),
    aft_N=round(m['aft_N'], 4),
    hull_mm2=round(m['hull_mm2'], 1),
    tilt_deg=round(m['tilt_deg'], 4),
    edge_delta_mm=round(m['edge_delta_mm'], 4),
    live_stone_bed_mu=live_mu,
    stone_pos=m['pose'][:3].round(6).tolist(),
)
(OUT_DIR / 'object_probe.json').write_text(json.dumps(out, indent=2) + '\n')
print('OBJECT_PROBE:', json.dumps(out, indent=2), flush=True)
