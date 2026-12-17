from morphlab import genplan as g,gendyn as d
from pathlib import Path
import json,csv
root=Path('results/p2close');g.out=root/'plans';g.out.mkdir(exist_ok=True)
g.cases=[('CloseV'+str(i),50,'f13') for i in range(4)]
tasks=[(i,x,z,h,D) for h in ['sphere','rock'] for D in [46,54] for i in range(4) for x,z in [(0,0),(-8,0),(8,0),(0,-8),(0,8)]]
def load(arg):
 a,mode,sign=arg
 globals()['pulse']=sign;globals()['steps']=[]
 r=dynamic((a,mode))
 assert len(steps)==max(0,min(500,int(r[20])-499))
 return [sign,*r,len(steps),sum(steps)/1000]
variant=d.variant;np=d.np;mj=d.mj;cols=d.cols
exec(d.s.replace('def run(', 'def dynamic(').replace('  mj.mj_forward(m,d)','  d.xfrc_applied[-1,0]=pulse*.25 if 500<=k<1000 else 0.\n  if 500<=k<1000:steps.append(float(d.xfrc_applied[-1,0]))\n  mj.mj_forward(m,d)'))
assert 'xfrc_applied[-1,0]' in d.s.replace('  mj.mj_forward(m,d)','  d.xfrc_applied[-1,0]')
if __name__=='__main__':
 if not list(g.out.glob('*.json')):
  with g.Pool(22) as pool:pool.map(g.work,tasks,chunksize=1)
 plans=[a for f in sorted(g.out.glob('*.json')) for a in json.load(open(f)) if a['data']]
 with g.Pool(22) as pool,open(root/'loads.csv','w') as z:
  w=csv.writer(z);w.writerow(['sign','shape','D',*next(csv.reader(open('results/arch25/results.csv'))),'pulse_samples','pulse_Ns'])
  for r in pool.imap_unordered(load,[(a,mode,s) for a in plans for mode in ['base','s2345'] for s in [0,-1,1]]):w.writerow(r);z.flush()
