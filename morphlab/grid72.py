from morphlab import budget as b, budgetmore as more, wrap
from morphlab.budget import *
import time,json
root=folder/'grid72';root.mkdir(exist_ok=True);b.out=more.out=root
grid={('S072' if i==j==2 else f'W72{i}{j}'):(i,j) for i in range(5) for j in range(5)}
def scan(n):
 if n!='S072':wrap.build(n)
 m=disc(n);d=mj.MjData(m);mj.mj_forward(m,d);base=disc('S072')
 for key in ['body_mass','jnt_range','jnt_axis','actuator_gainprm','jnt_actfrcrange','exclude_signature']:
  assert np.array_equal(getattr(m,key),getattr(base,key)),key
 g=json.loads(Path('results/stress128',n,'report.json').read_text())
 for key,val in json.loads(Path('results/stress128/S072/report.json').read_text())['genome'].items():
  if key not in ('width','radius'):assert val==g['genome'][key]
 i,j=grid[n];r=dict(name=n,w=[-5,-2,0,2,5][i],r=[-5,-2,0,2,5][j],span_mm=(d.xanchor[16,2]-d.xanchor[1,2])*1000,radius=g['genome']['radius'],pen0=g['pen_mm'])
 cases=[];elig=0;ov=0
 for k in [2,5,9,11,102,108,3,7]:
  for h in [-2,-1,0,1,2]:
   case=(n,k,h);z=init(case)
   if not z:continue
   elig+=1;a=np.array(z[2]);over=max([len(list(v)) for flag,v in groupby((a[:,[35,39,50]]>.01).all(1)) if flag]+[0])>=30
   ov+=int(over)
   if over and min(a[380:,39])>.01 and min(a[380:,50])>.01 and max(a[380:,33:36].sum(1))<=.01:cases.append(case)
 r.update(eligible=elig,overlap=ov,swaps=len(cases),starts=str(sorted(cases)))
 return r,sorted(cases)
def test(arg):
 r,cases=arg;n=r['name'];starts[n]=cases
 rows=first(n) if cases else []
 if rows:write(n+'_first.csv',rows)
 more.firstrows=rows
 if rows:print(more.extend(n),flush=True)
 r['returns']=sum(int(v['return_swap'])*int(v['stable']) for v in rows)
 return r
if __name__=='__main__':
 with Pool(20) as pool:
  pending=set(grid);tasks={};results=[]
  while pending or tasks:
   for n in list(pending):
    if Path('results/stress128',n,'report.json').exists():
     tasks[n]=pool.apply_async(scan,(n,));pending.remove(n)
   for n,f in list(tasks.items()):
    if not f.ready():continue
    a=f.get()
    if isinstance(a,tuple):
     print(a[0],flush=True);tasks[n]=pool.apply_async(test,(a,))
    else:
     results.append(a);del tasks[n];write('progress.csv',results)
   time.sleep(.3)
