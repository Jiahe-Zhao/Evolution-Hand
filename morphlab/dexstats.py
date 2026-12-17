from morphlab.dex import *
rs=read(out/'pilot.csv')+read(out/'extra.csv')
key=lambda r:tuple(r[i] for i in ('name','task','trial','code'))
null=read(out/'null.csv')
assert sorted(map(key,null))==sorted(key(r) for r in rs if r['passed']=='1')
bad={key(r) for r in null if r['passed']=='1'}
print('passive',len(bad),'video',bad.intersection(map(key,read(out/'selected.csv'))))
names=sorted(set(r['name'] for r in rs))
assert len(names)==91
tasks='out in turn swap flip'.split()
with open(out/'byhand.csv','w') as f:
 w=csv.writer(f);w.writerow(['name']+[t+'_'+s for t in tasks for s in ['runs','pass','continuous']])
 for n in names:
  row=[n]
  for t in tasks:
   a=[r for r in rs if r['name']==n and r['task']==t];b=[r for r in a if r['passed']=='1' and key(r) not in bad]
   row.extend([len(a),len(b),sum(int(r['gap'])==0 for r in b)])
  w.writerow(row)
  if all(row[2::3]) or n in hands:print(row)
d=read(out/'byhand.csv')[1:]
for t in tasks:
 a=np.array([[int(r[t+'_'+s]) for s in ['runs','pass','continuous']] for r in d])
 print(t,(a>0).sum(0),a.sum(0))
