from morphlab.budget import *
def audit(n):
 best=max(read(out/(n+'.csv')),key=lambda r:float(r['tilt']))
 case=(n,int(best['trial']),int(best['j']))
 m,d,*_=setup(*case)
 a=np.load(out/(n+'.npy'));tr=[]
 for b in a:
  d.ctrl[:]=b[53:];mj.mj_step(m,d);F,p=contact(m,d);tr.append([*d.qpos,*F,p,*d.ctrl])
 tr=np.array(tr);r=measure(case,best['code'],tr);r['error']=np.abs(a-tr).max()
 assert r['error']<1e-7 and r['stable'] and r['return_swap']
 assert max([len(list(g)) for k,g in groupby((a[:380,[35,39,50]]>.01).all(1)) if k]+[0])>=30
 return r
if __name__=='__main__':
 first=read(out/'first.csv')
 valid=[n for n in names if any(r['name']==n and r['stable']==r['return_swap']=='1' for r in first)]
 assert len(valid)==35
 with Pool(12) as pool:res=pool.map(audit,valid)
 write('verified.csv',res)
 results=[];morph={int(r['id']):r for r in read(next(Path('results/stress128').glob('*.csv')))}
 for d in pre:
  n=d['name'];r=next((b for b in res if b['name']==n),{})
  status='verified' if r else 'no_return_stable' if starts[n] else 'no_swap' if int(d['active']) else 'no_roll_start'
  a=dict(name=n,status=status,active_starts=d['active'],overlap_starts=d['overlap'],swap_starts=len(starts[n]),seeds=32 if starts[n] else 0,extensions=768 if r else 0)
  for k in ['tilt','peak_N','loss_ms','loss_pct','gap','ms','peak','maxshift','drift','rotDrift','contacts','error']:a[k]=r.get(k,'')
  for t in [60,90,150]:a['pass'+str(t)]=int(r.get('tilt',0)>=t)
  for k in ['thumb','fingers','width','radius','ratio','mount','angle','lateral']:a[k]=morph[int(n[1:])][k]
  results.append(a)
 write('byhand.csv',results)
 for lo in [0,60,90,150]:
  q=[r for r in res if r['tilt']>=lo]
  print(lo,len(q),'metrics peak_N loss_ms loss_pct',np.round(np.percentile([[r[k] for k in ['peak_N','loss_ms','loss_pct']] for r in q],[0,50,100],axis=0),2) if q else '')
 for r in sorted(res,key=lambda r:-r['tilt']):
  print(r['name'],*(round(r[k],2) for k in ['tilt','peak_N','loss_ms','loss_pct','gap']))
