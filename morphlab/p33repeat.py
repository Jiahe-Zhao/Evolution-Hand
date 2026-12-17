from morphlab.p33confirm import *
if __name__=='__main__':
 O=json.load(open(root/'3304.json'))
 target={'G2_4_00','G1_5_06','G2_6_14','I_6_12'}
 refs=[r for r in csv.DictReader(open(root/'HRaw.csv')) if r['name'] in target]
 chosen=[]
 for name in sorted(target):
  for h in shapes:
   a=[r for r in refs if r['name']==name and r['h']==h]
   chosen+=sorted(a,key=lambda r:(int(r['all9']),int(r['stable'])),reverse=True)[:1]+sorted(a,key=lambda r:int(r['stable']))[:1]
 with Pool(15) as pool:
  rows=pool.map(task,[(int(r['t']),r['name'],next(o for o in O if o['i']==int(r['i']) and o['shape']==r['h'])) for r in chosen])
 for a,b in zip(chosen,rows):
  assert all(int(a[k])==b[k] for k in ['stable','all9','load','push','twist','valid'])
  if b['valid']:assert abs(float(a['slip'])-b['slip'])<1e-6
 dump('repeat',rows);print(len(rows),'replays verified')
