from morphlab.disc import *
data=read(out/'pilot.csv')+read(out/'disc.csv')
for r in data:
 r['supported']=0
 if r['task']!='disc':continue
 a=np.load(out/f"{r['name']}_disc_{r['trial']}_{r['code']}.npy")
 axes=Rotation.from_quat(np.roll(a[:,28:32],-1,axis=1)).as_matrix()[:,:,2]
 F=a[:,32:51];zones=np.stack([F[:,4*i+1:4*i+4].sum(1) for i in range(4)]+[F[:,16:].sum(1),F[:,[0,4,8,12]].sum(1)],1)
 stop=np.flatnonzero(((zones>.01).sum(1)<2)|(a[:,52]>.8))
 r['supported']=np.degrees(np.arccos(np.clip(axes[:stop[0] if len(stop) else len(a)]@axes[0],-1,1))).max(initial=0)
with open(out/'results.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
for n in hands:
 for t in ['in','out','turn','swap','flip','disc']:
  rows=sorted([r for r in data if r['name']==n and r['task']==t],key=lambda r:(int(r['trial']),r['code']))
  b=[r for r in rows if r['passed']=='1']
  print(n,t,len(rows),len(b),sum(r['gap']=='0' for r in b),round(max(r['supported'] for r in rows),2))
