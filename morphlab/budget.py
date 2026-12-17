from morphlab import rolling as rr
from morphlab.rolling import *
out=folder/'budget';out.mkdir(exist_ok=True)
pre=read(folder/'relay'/'byhand.csv')[1:]
rs=read(folder/'relay'/'pilot.csv')+read(folder/'relay'/'extra.csv')
names=[d['name'] for d in pre];assert len(set(names))==90
starts={n:sorted(set((n,int(r['trial']),int(r['code'].split('_')[0])) for r in rs if r['name']==n and r['swap']=='1')) for n in names}
seeds=[457,336,490,81,275,156,108,237,290,1017,835,867,214,570-400,33,57,79,287,298,421,436,385,398,13,28,42,76,830,897,951,942,1002]
def measure(case,code,a):
 m,base,tr,x,y,ref,N=init(case)
 r=evaluate(case,code,a,ref,N)
 f=a[:,32:51].sum(1);r.update(j=case[2],peak_N=max(f),loss_ms=int((f<.01).sum()),loss_pct=100*(f<.01).mean())
 return r
def first(n):
 rr.cases=starts[n];rows=[]
 for i,seed in enumerate(seeds):
  ci=i%len(rr.cases);case=rr.cases[ci]
  b=init(case);assert b
  z=np.array(b[2]);assert min(z[380:,39])>.01 and min(z[380:,50])>.01 and max(z[380:,33:36].sum(1))<=.01
  d,a=trial((ci,seed),2);r=measure(case,str(seed),a)
  r['stable']*=int(len(a)==2340);r['passed']*=r['stable'];rows.append(r)
 return rows
def write(file,rows):
 with open(out/file,'w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
 with Pool(21) as pool:
  rows=[]
  for a in pool.imap_unordered(first,[n for n in names if starts[n]]):
   rows.extend(a);write('first.csv',rows);print(a[0]['name'],sum(r['stable']*r['return_swap'] for r in a),flush=True)
