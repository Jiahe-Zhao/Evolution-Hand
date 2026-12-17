from check import *
import hashlib,tarfile
def verify():
 data=read('geometry');assert len(data)==1440
 assert all(abs(u['mass_g']-35.947168406)<1e-6 and abs(u['torque']-17.2)<1e-6 for u in data)
 geo={v['name'] for v in data};seen=set();pick=[]
 for r in R:
  hist=defaultdict(list)
  for k in range(7):
   for v in rows(r,k):seen.add(v['name'])
   for v in raw(r,k):
    for s in ('ABD' if not k else v['side']):hist[s,v['name']].append(v)
   a=arc(r,k);assert len(a)==len(hist)
   for v in a:
    tmp=hist[v['side'],v['name']]
    assert len(tmp)==v['trials'] and sum(x['all9'] for x in tmp)==v['success'] and sum(x['stable'] for x in tmp)==v['held']
   for s,t in itertools.product('ABD',T):
    roles={v['role']:v['name'] for v in a if v['side']==s and v['t']==t and v['role']!='reserve'}
    g=[v for v in rows(r,k+1) if v['side']==s and v['t']==t]
    assert set(roles.values())=={v['name'] for v in g if v['born']<=k}
    for v in g:
     if v['born']==k+1 and s in 'BD':
      assert v['a']==roles['leader']
      if s=='B':assert v['b']==roles['recall']
     if s=='A':assert not v['a'] and not v['b']
  pick+=rows(r,8)
 assert geo==seen
 with tarfile.open('models.tar.gz') as tar:
  sel=json.load(tar.extractfile('selected.json'));assert len(sel)==90
  for v,u in zip(sel,pick):
   assert v.pop('sha256')==hashlib.sha256(tar.extractfile(v['name']+'.xml').read()).hexdigest() and u==v
 z=read('replay');assert len(z)>700
 by={}
 for r,k in itertools.product(R,(0,6,7,8)):
  by.update({(35100+10*r+k,v['name'],v['h'],v['i']):(v['mask'],v['stable']) for v in raw(r,k)})
 assert all(by[v['bank'],v['name'],v['shape'],v['i']]==(v['mask'],v['stable']) for v in z)
 print('verified geometry, archive history, parentage, replay, models',len(geo),len(z),len(set(v['name'] for v in pick)),len(set((v['t'],*genes(v)) for v in pick)))
if __name__=='__main__':verify()
