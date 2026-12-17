from morphlab.p33round import *
def verify(arg):
 t,name,o,r=arg;P.xml=lambda t:H.hand(name)
 try:a=B.run((t,o))
 finally:P.xml=xml
 b=a[0];mask=''.join(str(v['passed']) for v in a[1:]) or '0'*9
 assert r['mask']==mask and int(r['stable'])==b['passed'],(r,mask)
 if b['valid']:
  assert abs(float(r['total_mJ'])-b['total_mJ'])<1e-7 and abs(float(r['slip'])-b['slip'])<1e-7
  if b['passed']:
   for key in ['palm','wrap','dual']:
    if r[key]:assert b[key]==int(r[key])
 return dict(name=name,bank=o['seed'],shape=o['shape'],i=o['i'],stable=b['passed'],mask=mask)
def loadfile(n):return list(csv.DictReader(open(folder/(n+'.csv'))))
if __name__=='__main__':
 setup()
 with Pool(8) as pool:
  allhands={};tests=[]
  for r in range(1,7):
   for k in range(9):
    if not state(r,k).exists():continue
    tag=f's{r}_{k}'
    for a in loadfile(tag):
     v=dict(a,t=int(a['t']),**{j:float(a[j]) for j in keys})
     allhands[v['name']]=v
    if k not in [0,6,8]:continue
    O=json.load(open(folder/f'{33500+r*10+k}.json'));raw=loadfile(tag+'raw')
    for t in '456':
     for side in (['I'] if k==0 else ['E','R']):
      D=[v for v in raw if v.get('side','I')==side and v['t']==t]
      for q in [lambda z:z['all9']=='1',lambda z:z['stable']=='1' and z['all9']=='0',lambda z:z['valid']=='1' and z['stable']=='0']:
       row=next((v for v in D if q(v)),None)
       if row:tests.append((int(t),row['name'],next(o for o in O if o['shape']==row['h'] and o['i']==int(row['i'])),row))
  for rr in range(11,17):
   for a in loadfile(f's{rr}_9'):
    allhands[a['name']]=dict(a,t=int(a['t']),**{j:float(a[j]) for j in keys})
  if sys.argv[1]=='geo':
   rows=pool.map(check.audit,list(allhands.values()));E.dump('geometry',rows);print('verified',len(rows));assert len(rows)==1692;sys.exit(0)
  assert len(allhands)==1692 and state(6,8).exists()
  z=pool.map(verify,tests);E.dump('crosscheck',z);print('passed',len(z))
