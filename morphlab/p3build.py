from morphlab.gen8 import *
from morphlab.wrap import build
import gc,sys
out=Path('results/p3');tag=sys.argv[1]
for r in json.load(open(out/(tag+'pick.json'))):
 n=r['name'];p=Path('results/stress128')/n
 if not (p/'report.json').exists():export(np.array(r['g']),p)
 report=json.load(open(p/'report.json'))
 assert list(report['genome'].values())==r['g'] and report['pen_mm']<=.8 and report['gpu_steps']==5
 build(n);gc.collect();torch.cuda.empty_cache()
