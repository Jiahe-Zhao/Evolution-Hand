from morphlab.gen8 import *
import gc
base=Path('results/stress128')
g=np.array(list(json.loads((base/'S072/report.json').read_text())['genome'].values()))
for i,j in sorted([(i,j) for i in range(5) for j in range(5) if (i,j)!=(2,2)],key=lambda p:abs(p[0]-2)+abs(p[1]-2)):
 n=f'W72{i}{j}';a=g.copy();a[2:4]*=np.array([.95,.98,1.,1.02,1.05])[[i,j]]
 if not (base/n/'report.json').exists():
  export(a,base/n);gc.collect();torch.cuda.empty_cache()
