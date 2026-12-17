from morphlab.envelope import *
from collections import Counter
dest=Path('results/graspP2');dest.mkdir(exist_ok=True)
def measure(c):
 n,h,D=c;m,d=model(*c);rows=[]
 for l,folder in enumerate([out,Path('results/wrapslow')]):
  for row in csv.DictReader(open(folder/'runs.csv')):
   if (row['name'],row['shape'],int(row['mm']))!=c:continue
   k=int(row['trial']);row.update(speed=l,wrap=0,angle=0,prox_ms=0)
   if row['reason']!='init':
    a=np.load(folder/f'{n}{h}{D}_{k}.npy')
    if row['reason']=='ok':
     angles=[];prox=0
     for b in a[-100:]:
      d.qpos[:]=b[:32];mj.mj_fwdPosition(m,d)
      normals=[];opp=[];middle=False
      for con in d.contact:
       if con.dist>=0 or 19 not in con.geom:continue
       g=min(con.geom);v=con.frame[:3]*(1 if con.geom[0]==19 else -1)
       if g>=16:normals.append(v.copy())
       elif g%4!=0:
        opp.append(v.copy());middle|=g%4 in (1,2)
      prox+=middle
      angles.append(max([0]+[np.degrees(np.arccos(np.clip(x@y,-1,1))) for x in normals for y in opp]))
     row.update(wrap=int(min(angles)>=100 and prox>=90),angle=round(min(angles),2),prox_ms=prox)
   rows.append(row)
 assert len(rows)==96
 return rows
if __name__=='__main__':
 with Pool(16) as pool:rows=sum(pool.map(measure,cases),[])
 with open(dest/'detail.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 with open(dest/'summary.csv','w') as f:
  w=csv.writer(f);w.writerow('name shape mm wrap hold init drop depth thumb digits'.split())
  for c in cases:
   rs=[r for r in rows if (r['name'],r['shape'],int(r['mm']))==c];t=Counter(r['reason'] for r in rs)
   data=[*c,sum(r['wrap'] for r in rs),*[t[k] for k in 'ok init drop depth thumb digits'.split()]];print(*data);w.writerow(data)
