from pathlib import Path
import json,itertools,xml.etree.ElementTree as E
import numpy as np
from scipy.spatial.transform import Rotation as R
root=Path(__file__).resolve().parents[2];out=root/'outputs/rigid_pebble_1130';allr={}
for side in ['left','right']:
 tree=E.parse(root/'assets/rigid_pebble_1130'/('object_50g.xml' if side=='left' else 'object_50g_right.xml'));mesh=tree.find(".//mesh[@name='peb0']");v=np.fromstring(mesh.get('vertex'),sep=' ').reshape(-1,3);foot=tree.find(".//geom[@name='foot0']");v=np.vstack([v,np.array(list(itertools.product([-1,1],repeat=3)))*np.fromstring(foot.get('size'),sep=' ')+np.fromstring(foot.get('pos'),sep=' ')])
 for profile in ['elliptic10','elliptic100']:
  tag=f'{side}_antipodal_10mm_grip0.75_com_solver_{profile}';z=np.load(out/(tag+'.npz'));m=json.loads((out/(tag+'_result.json')).read_text());names=list(map(str,z['body_names']));idx=next(i for i,n in enumerate(names) if n.endswith('/item'));b=z['body_q'];t=z['time'];rot=R.from_quat(b[:,idx,3:]).as_matrix();world=np.einsum('tij,vj->tvi',rot,v)+b[:,idx,None,:3];gap=(world[:,:,2].min(1)-.027)*1000;freeze=m['wrist_freeze_time_s'];ref=np.searchsorted(t,freeze or m['lift_gate_started_s']);r={'reference_time_s':float(t[ref]),'bottom_clearance_at_reference_mm':float(gap[ref]),'max_bottom_clearance_mm':float(gap.max()),'final_bottom_clearance_mm':float(gap[-1])}
  for dt in [.1,.5,1]:
   k=min(np.searchsorted(t,t[ref]+dt),len(t)-1);r[str(dt)]={'bottom_clearance_mm':float(gap[k]),'stone_origin_drop_mm':float((b[ref,idx,2]-b[k,idx,2])*1000)}
   for link in ['link_1_2','link_2_3']:
    j=next((i for i,n in enumerate(names) if n.endswith('/'+link)),None)
    if j is not None:r[str(dt)][link+'_origin_dz_mm']=float((b[k,j,2]-b[ref,j,2])*1000)
  allr[side+'_'+profile]=r
(root/'docs/evidence/rigid_pebble/hold_clearance_audit.json').write_text(json.dumps(allr,indent=2)+'\n');print(json.dumps(allr,indent=2))
