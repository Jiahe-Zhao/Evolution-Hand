from pathlib import Path
import numpy as np,csv,json
base=Path('results/feedback25')
data={}
for f in Path('results/static25b').glob('L*.json'):
 for a in json.load(open(f)):
  t=a['data']
  if not t:continue
  y=np.zeros(7);mask=np.zeros(4)
  for i,F,n in zip(t['active'],t['force_N'],t['normal_N']):
   j=5 if i<16 and i%4==0 else i//4
   y[j]+=n
   if j==5:y[6]+=F[2];mask[i//4]=1
  data[f"{a['name']}_{a['dx']}_{a['dz']}_{a['trial']}"]=y,mask
names='index middle ring little thumb palm palm_up'.split()
R=list(csv.DictReader(open(base/'results.csv')))
assert len(R)==405
with open(base/'contact.csv','w') as f:
 w=csv.writer(f);w.writerow(['id','mode','window',*['target_'+s for s in names],*names,'palm_min','up_min','hand_z','shift_mm','same_palm_fn','other_palm_fn','same_up','other_up','max_offset'])
 for r in R:
  ID=r['id'];mode=r['mode'];y,mask=data[ID]
  A=np.load(base/f'{mode}_{ID}.npz')['a']
  if mode=='ramp':assert np.array_equal(A[:,:21],np.load(Path('results/dyn25')/f'ramp_{ID}.npz')['a'])
  for window,l,h in [('release',-19,0),('early',1,100),('end',1901,2000),('last',A[-1,0]-99,A[-1,0])]:
   b=A[(A[:,0]>=l)&(A[:,0]<=h)]
   if len(b)!=h-l+1:continue
   scale=np.minimum(1.,1+b[:,0]/300).mean()
   w.writerow([ID,mode,window,*(y*scale),*b[:,7:14].mean(0),b[:,12].min(),b[:,13].min(),b[:,14].mean(),b[:,5].max(),*[b[:,j:j+4].mean(0)@m for j in (25,21) for m in (mask,1-mask)],b[:,-1].max()])
