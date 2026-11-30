#!/usr/bin/env python3
"""Run physical tests and paired timing; no training or model optimization."""
from pathlib import Path
import subprocess,sys,json
r=Path(__file__).resolve().parents[1]
py=sys.executable
out=r/'outputs/rigid_validation'
out.mkdir(parents=True,exist_ok=True)
jobs=[]
for side in ['left','right']:
 jobs.append(('motion_'+side,['--mode','motion','--side',side]))
 for region in ['link_2_0','link_2_3']:
  jobs.append(('contact_'+side+'_'+region,['--mode','contact','--side',side,'--region',region]))
 jobs.append(('no_contact_'+side,['--mode','contact','--side',side,'--no-contact']))
jobs.append(('cpu_contact',['--mode','contact','--device','cpu']))
jobs += [('benchmark_soft',['--mode','benchmark','--kind','soft']),('benchmark_rigid_same_dt',['--mode','benchmark','--dt','.000125']),('benchmark_rigid',['--mode','benchmark'])]
rows=[]
for name,args in jobs:
 with (out/(name+'.log')).open('w') as log:
  result=subprocess.run([py,'-u','scripts/validate_rigid_hand.py',*args,'--out',str(out/(name+'.json'))],cwd=r,stdout=log,stderr=subprocess.STDOUT)
 row=dict(name=name,passed=result.returncode==0,returncode=result.returncode)
 rows.append(row);print(json.dumps(row),flush=True)
(out/'acceptance.json').write_text(json.dumps(rows,indent=2))
sys.exit(0 if all(x['passed'] for x in rows) else 1)
