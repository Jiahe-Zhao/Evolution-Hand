from morphlab.p26dyn import *
def repeat(h,i,j):
 o=sample(h,2604,i);rng=np.random.default_rng([2605,i,shapes.index(h),j])
 o['i']=i*5+j;o['base']=i;o['repeat']=j
 if j:
  o['x']+=rng.uniform(-1,1);o['z']+=rng.uniform(-1,1)
  if h!='sphere':
   o['yaw']+=rng.uniform(-2,2);o['tilt']+=rng.uniform(-2,2)
   o['quat']=np.roll(R.from_euler('yx',[o['yaw'],o['tilt']],degrees=True).as_quat(),1).tolist()
 return o
if __name__=='__main__':
 p=out/'2604.json'
 if not p.exists():
  with Pool(20) as pool:p.write_text(json.dumps(pool.map(position,[repeat(h,i,j) for h in shapes for i in range(16) for j in range(5)])))
 batch('rep'+sys.argv[1],80,2604,[5] if sys.argv[1]=='5' else [4,6])
