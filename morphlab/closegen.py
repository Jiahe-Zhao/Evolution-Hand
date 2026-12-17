from morphlab.gen8 import *
import gc
from morphlab.wrap import build
for i,g in enumerate([[1.24,.88,1.04,.92,1.03,1,-4,12],[1.08,1.02,.98,.97,.97,-2,6,15],[1.19,.94,1.08,.95,1.07,3,2,9],[.98,1.11,1.06,.93,.94,-1,-8,14]]):
 n='CloseV'+str(i);p=Path('results/stress128')/n
 if not (p/'report.json').exists():export(np.array(g),p)
 build(n);print('BUILT',n,flush=True);gc.collect();torch.cuda.empty_cache()
