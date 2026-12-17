from morphlab.p41 import *
a=list(csv.DictReader(open(out/'test.csv')));b=list(csv.DictReader(open(out/'stress.csv')))
assert len(a)==80 and len(b)==20
for u in b:
 n=u['name'];f,s=map(int,n[1:]);m=mj.MjModel.from_xml_path(str(out/(n+'.xml')));z=schema(m)
 d=np.load(out/(n+'.npy')); assert d.shape==(300,m.nu+1)
 for k,q in enumerate(targets(m,z)):
  tr=d[k*75:(k+1)*75];assert np.max(abs(tr[35,:-1]-q))<.01
  assert tr[-1,-1]==0 and np.max(abs(tr[-1,:-1]-d[74,:-1]))<.00001 and np.max(abs(tr[-1,:-1]))<np.deg2rad(.1)
  row=next(v for v in a if v['name']==n and v['phase']==['bend','spread','oppose','fist'][k])
  assert float(row['depth_mm'])<.1 and float(row['excess_rad'])<.001
  if k==2:assert int(row['touch_ms'])==400 and float(row['mean_N'])>.01
  else:assert float(row['depth_mm'])==0
for key in ['depth_mm','mean_N','error_rad','return_rad','excess_rad']:
 vals=[float(v[key]) for v in a if key!='mean_N' or v['phase']=='oppose'];print(key,min(vals),max(vals))
print('drives',sum(int(v['drives']) for v in b))
