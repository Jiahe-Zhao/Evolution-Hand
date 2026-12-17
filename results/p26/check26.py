from stats26 import *
S=read(['main200','topo200'],2603,200)
for t in [4,5,6]:
 a=S[t,'B','equal'];u=[r for r in load('success_repeat') if int(r['t'])==t]
 for r in u:
  if r['j']=='0':
   ref=next(s for s in a if key(s)==key(r))
   assert ref['ok'] and r['ok']=='1' and abs(float(r['slip'])-float(ref['slip']))<1e-6
 b=[int(r['ok']) for r in u if r['j']!='0'];print(t,sum(b),len(b),np.sum(np.array(b).reshape(-1,20).sum(1)>=16))
 print('all holds lacking palm, digits',sum(r['hold'] and float(r['palm'])<.05 for r in a),sum(r['hold'] and float(r['count'])<2 for r in a))
for mode in ['park6','park5']:
 a=S[6,'B','equal'];b=sorted([r for r in load('park') if r['mode']==mode],key=key)
 c=[(r,s) for r,s in zip(a,b) if r['valid'] and s['valid']=='1']
 print(mode,len(c),sum(r['hold'] for r,s in c),sum(s['reason']!='drop' for r,s in c),sum(r['ok'] for r,s in c),sum(int(s['ok']) for r,s in c))
