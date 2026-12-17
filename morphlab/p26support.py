from morphlab.p26under import *
x=json.load(open(out/'tune.json'))[0][1]
old=(0,1,1,1,1,0)
best=control(*x[:4])
def trial(j):
 rng=np.random.default_rng([2607,89,0,j]);dx,dz=rng.uniform(-1,1,2) if j else (0,0)
 obj=copy.deepcopy(o);obj['pos'][0]+=dx/1000;obj['pos'][2]+=dz/1000
 rows=[]
 for name,c,opt in [('old',orig,old),('under',best,x[-1])]:
  a=[];h=[];r=sim(m,d,6,obj,c,a,opt,h);rows.append(dict(name=name,j=j,dx=dx,dz=dz,**r))
  if not j:
   H=np.array(h);A=np.array(a)
   print(name,r)
   fields='ms low_z_mm index_z middle_z ring_z little_z low_Fz high_Fz palm_Fz index_N middle_N ring_N little_N low_N high_N palm_N slip depth'.split()
   write('ball_'+name,[dict(zip(fields,line)) for line in H]);np.save(out/('ball_'+name+'.npy'),A)
   print('650-700',H[650:700,[1,6,7]].mean(0),'free',H[700:,[1,6,7]].mean(0),'end',H[-100:,[1,6,7]].mean(0))
   if name=='old':assert abs(r['slip']-15.1987964)<1e-6
   else:
    assert r['ok'] and np.all(H[-100:,1]<-15)
    print('gap',np.where(H[700:,6]<.05)[0]);print('dz',(A[-1,32]-o['pos'][2])*1000)
    peak=r['depth'];slip=r['slip']
    for k in range(1500):
     mj.mj_step(m,d);slip=max(slip,1000*np.linalg.norm(d.qpos[30:33]-obj['pos'][:3]));peak=max([peak]+[-1000*c.dist for c in d.contact])
    print('2s',slip,peak)
    (out/'ball_extended.json').write_text(json.dumps(dict(slip=slip,depth=peak,xyz_mm=(1000*(d.qpos[30:33]-obj['pos'][:3])).tolist(),params=x)))
 return rows
if __name__=='__main__':
 z=trial(0)
 with Pool(16) as pool:rows=[r for a in pool.map(trial,range(1,21)) for r in a]
 write('ball_repeat',z+rows)
 for k in ['old','under']:
  print(k,[(r['reason'],round(float(r['slip'] or 0),2)) for r in rows if r['name']==k])
