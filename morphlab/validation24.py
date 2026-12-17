from morphlab.gen8 import *
from scipy.stats import qmc
import sys,gc,traceback
root=Path('results/validation24');root.mkdir(exist_ok=True)
genes=qmc.scale(qmc.LatinHypercube(8,seed=1215).random(24),[.8,.8,.85,.8,.85,-6,-7,0],[1.25,1.25,1.15,1.2,1.15,6,20,30])
if __name__=='__main__':
 for i in range(int(sys.argv[1]),24,int(sys.argv[2])):
  path=root/f'S{i:03}';path.mkdir(exist_ok=True)
  if (path/'status.json').exists():continue
  row=dict(id=i,g=genes[i].tolist())
  try:
   export(genes[i],path)
   row['status']='generated'
  except Exception as exc:
   row['status']=type(exc).__name__+': '+str(exc)
   (path/'error.txt').write_text(traceback.format_exc())
  (path/'status.json').write_text(json.dumps(row));gc.collect()
