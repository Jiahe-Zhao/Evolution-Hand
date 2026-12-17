from audit import *
import p3pick as p
for tag in 'GR':
 a=read(tag+'blind')
 assert len(a)==len({r['id'] for r in a})==64
 Y=np.array([[float(r[k]) for k in ['pinch','wrap','ind','space']] for r in a])
 print(tag,'blind',Y.mean(0),p.hv(p.front(Y)),p.hv(p.front(Y[:,:3])))
print('common',len(set(r['id'] for r in read('Gblind'))&set(r['id'] for r in read('Rblind'))))
for t in 'GR':
 assert len([r for r in read('rescreen') if r['tag']==t])==64
 for m in ['raw','updated']:
  sub=[r for r in read('finaltest') if r['tag']==t and int(r[m])]
  assert len({r['id'] for r in sub})==len(sub)==12
  print(t,m,*np.round(np.mean([[float(r[k]) for k in ['pin','wrap','ind','mean','score']] for r in sub],axis=0),4))
