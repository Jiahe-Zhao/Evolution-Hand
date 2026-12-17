from morphlab.gen8 import *
import gc
base=Path('results/stress128')
for n in ['H00','S034','S105']:
 g=BASE.copy() if n=='H00' else np.array(list(json.loads((base/n/'report.json').read_text())['genome'].values()))
 for i,x in enumerate([1.,1.15,1.29]):
  for j,y in enumerate([.86,1.,1.14]):
   a=g.copy();a[:2]=x,y;p=base/f'L{n}{i}{j}'
   if not (p/'report.json').exists():
    try:export(a,p)
    except ValueError as e:print('FAIL',p,e,flush=True)
    gc.collect();torch.cuda.empty_cache()
