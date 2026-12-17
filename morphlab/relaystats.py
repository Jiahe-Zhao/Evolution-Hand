from morphlab.relay import *
rs=read(out/'pilot.csv')+read(out/'extra.csv')
names=[r['name'] for r in read('results/p2native/paths.csv')]
def key(r):return (r['name'],r['trial'],r['code'].split('_')[0])
D=[]
for n in names:
 A=[r for r in rs if r['name']==n and r['active']=='1'];B=[r for r in rs if r['name']==n and r['active']=='0']
 keys={key(r) for r in A}&{key(r) for r in B}
 def best(rows):return round(max([float(r['supported']) for r in rows if key(r) in keys],default=0),2)
 def count(field):return len(set(key(r) for r in A if int(r[field])))
 D.append(dict(name=n,control=len(B)//4,active=len(A)//4,paired=len(keys),overlap=count('overlap'),swap=count('swap'),control_deg=best(B),active_deg=best(A),swap_deg=best([r for r in A if int(r['swap'])]),flip=sum(int(r['passed']) for r in A),control_flip=sum(int(r['passed']) for r in B)))
 if n in hands:print(D[-1])
with open(out/'byhand.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=D[0]);w.writeheader();w.writerows(D)
D=[d for d in D if d['name']!='H00']
for k in list(D[0])[1:]:
 a=[d[k] for d in D];print(k,sum(a),np.count_nonzero(a),max(a))
print(max(D,key=lambda r:r['swap_deg']))
for k in ['control_deg','active_deg']:
 print(k,np.median([d[k] for d in D if d['paired']]))
print('better',sum(d['active_deg']>d['control_deg'] for d in D))
