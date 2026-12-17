from results import *
a=read('details');c=read('comparison');q=read('finalists')
assert len(a)==18 and len(q)==36 and len(read('geometry'))==1692
for t in [0,4,5,6]:
 g=[r for r in a if not t or r['t']==t]
 print(t,'totals',sum(r['E9'] for r in g),sum(r['R9'] for r in g),sum(r['common'] for r in g))
 by=[z for z in c if z['t']==t and z['metric']=='all9'][0]
 print('comparison',by)
 print('check',np.mean([r['E9']-r['R9'] for r in g])*100/128)
 assert np.isclose(np.mean([r['E9']-r['R9'] for r in g])*100/128,by['mean'])
if Path('crosscheck.csv').exists():print('crosscheck',len(read('crosscheck')))
print('observed',Counter(z['side'] for z in q))
