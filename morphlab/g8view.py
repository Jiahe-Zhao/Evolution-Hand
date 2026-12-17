import numpy as np, mujoco as mj, matplotlib.pyplot as plt,json
from pathlib import Path
from scipy.spatial.transform import Rotation as R
root=Path('results/gen8')
fig,axs=plt.subplots(3,4,figsize=(10,10))
labels=['Reference','Thumb +10%','Thumb -10%','Fingers +10%','Fingers -10%','Width +10%','Width -10%','Radius +10%','Ratio +10%','Base -4 mm','Angle +10 deg','MCP +/-15 deg']
rows=[]
for i,ax in enumerate(axs.flat):
 path=root/f'H{i:02d}';m=mj.MjModel.from_binary_path(str(path/'scene.mjb'));d=mj.MjData(m);mj.mj_fwdPosition(m,d)
 s=np.load(path/'skin.npz');v=s['vertices']*1000
 names=list(s['bone_names']);rest=s['rest_body_q']
 if i==0:base=v
 errors=[]
 for j in range(6,25):
  b=m.geom_bodyid[j];z=names.index(m.body(b).name.split('Geometry_')[-1])
  expected=R.from_quat(rest[7,3:]).inv().apply(rest[z,:3]-rest[7,:3])
  actual=(d.xpos[b]-d.xpos[8])@d.xmat[8].reshape(3,3)
  errors.append(np.linalg.norm(expected-actual)*1000)
 row=json.loads((path/'report.json').read_text());row['rest_error_mm']=max(errors);rows.append(row)
 print(i,round(max(errors),6),np.abs(v-base).max())
 ax.scatter(base[:,2],base[:,0],s=.3,color='#ed9566')
 ax.scatter(v[:,2],v[:,0],s=.35,c=v[:,1],cmap='GnBu',vmin=-15,vmax=42)
 ax.set(xlim=(-68,79),ylim=(-22,170),aspect='equal');ax.set_title(f'H{i:02d}  '+labels[i]);ax.axis('off')
fig.tight_layout();fig.savefig(root/'preview.png',dpi=110)
(root/'summary.json').write_text(json.dumps(rows,indent=2))
