from morphlab.native import *
def check(name):
 m=mj.MjModel.from_binary_path('results/gen8/H00/scene.mjb' if name=='H00' else f'results/stress128/{name}/scene.mjb')
 d=mj.MjData(m);good=[];touch=np.load(out/f'{name}.npz')['touch']
 for k,i in touch:
  peak=0
  for t in np.linspace(0,1,31):
   d.qpos[:32]=qs[k]*t;mj.mj_fwdPosition(m,d)
   mask=d.contact.dist<0;g=d.contact.geom[mask]
   peak=max(peak,-1000*d.contact.dist[mask][(g.min(1)>=6)&(g.max(1)<25)].min(initial=0))
   if peak>.8:break
  if peak<=.8:good.append([int(k),int(i)])
 (out/f'{name}.json').write_text(json.dumps(good))
 return [name,len(touch),len(good),len(set(i for k,i in good))]
if __name__=='__main__':
 names=[r['name'] for r in csv.DictReader(open(out/'p2.csv'))]
 with Pool(10) as pool,open(out/'paths.csv','w') as f:
  w=csv.writer(f);w.writerow(['name','touch','straight','pairs']);w.writerows(pool.map(check,names))
