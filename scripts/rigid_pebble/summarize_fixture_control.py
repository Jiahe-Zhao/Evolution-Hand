"""Plot and archive measured fixed-jaw control results; no simulation changes."""
from pathlib import Path
import json
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'outputs/rigid_pebble_1130/fixture_control'
DST = ROOT / 'docs/evidence/rigid_pebble/fixture_control'
DST.mkdir(parents=True, exist_ok=True)
s = json.loads((SRC / 'comparison_summary.json').read_text())
fig, ax = plt.subplots(3, 2, figsize=(12, 10), constrained_layout=True)
for profile, color in [('base', 'gray'), ('elliptic10', 'tab:blue'), ('elliptic100', 'tab:orange')]:
    for col, mode in enumerate(['guided', 'free']):
        a = np.genfromtxt(SRC / f'{profile}_{mode}.csv', delimiter=',', names=True)
        for row, field in enumerate(['drop_mm', 'left_N', 'up_N' if col == 0 else 'rotation_deg']):
            ax[row, col].plot(a['time_s'], a[field], color=color, label=profile)
        ax[1, col].plot(a['time_s'], a['right_N'], color=color, linestyle='--')
ax[0, 0].set_title('Guided stone: rotation constrained, vertical slide free')
ax[0, 1].set_title('Free stone: rotation and translation unconstrained')
for col in range(2):
    for row, label in enumerate(['Downward slip (mm)', 'Jaw normal force (N)', 'Upward force (N)' if col == 0 else 'Rotation (deg)']):
        ax[row, col].set(xlabel='Time (s)', ylabel=label)
        ax[row, col].grid(alpha=.25)
        ax[row, col].legend(fontsize=8)
ax[2, 0].axhline(.05 * 9.81, color='black', linestyle=':', label='Weight 0.4905 N')
ax[2, 0].legend(fontsize=8)
fig.suptitle('Same 50 g stone, friction 0.9, initial preload ~0.75 N per jaw\nFixed jaw gap; no floor. Dashed force = right jaw. Free cases lose preload.')
fig.savefig(SRC / 'fixture_comparison.png', dpi=160)
for pattern in ['*.json', '*.csv']:
    for p in SRC.glob(pattern):
        shutil.copy2(p, DST / p.name)
shutil.copy2(SRC / 'fixture_comparison.png', DST / 'fixture_comparison.png')
checks = {'elliptic10_refined_drop_delta_mm': s['elliptic10']['refined']['final_drop_mm'] - s['elliptic10']['runs']['guided']['final_drop_mm'], 'slip_reduction_ratio': s['elliptic10']['runs']['guided']['final_drop_mm'] / s['elliptic100']['runs']['guided']['final_drop_mm'], 'all_runs_under_0_8mm': all(r['max_overlap_mm'] < .8 for v in s.values() for r in v['runs'].values())}
(DST / 'checks.json').write_text(json.dumps(checks, indent=2) + '\n')
print(json.dumps(checks, indent=2))
