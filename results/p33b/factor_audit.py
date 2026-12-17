from evaluate import *
a=[]
for r in R:
 bank=33609+r*10;objs=json.load(open(str(bank)+'.json'))
 data=get(r+10,9,True);params=get(r+10,9)
 assert len(data)==384 and len(objs)==32 and len(params)==12
 for t in T:
  for f in [0,1]:
   def choose(k):
    v=[z for z in data if z['side']==f'M{k}D{f}' and z['t']==t]
    return sorted(v,key=lambda z:(z['h'],z['i']))
   for x,y in zip(choose(0),choose(1)):
    assert (x['i'],x['h'])==(y['i'],y['h'])
    a.append(dict(rep=r,t=t,h=x['h'],i=x['i'],thin=f,**{'ref_'+k:x[k] for k in ['valid','stable','all9']},**{'move_'+k:y[k] for k in ['valid','stable','all9']}))
assert len(a)==1152
write('mount_pairs',a)
b=[]
for t in [0]+T:
 for h in ['all']+H:
  v=[q for q in a if (t==0 or q['t']==t) and (h=='all' or q['h']==h)]
  joint=[q for q in v if q['ref_valid'] and q['move_valid']]
  stable=[q for q in v if q['ref_stable'] and q['move_stable']]
  out=dict(t=t,shape=h,N=len(v),common_valid=len(joint),common_stable=len(stable))
  for k in ['ref','move']:
   for g in ['valid','stable','all9']:out[k+'_'+g]=sum(u[k+'_'+g] for u in v)
   out[k+'_initMatchedStable']=sum(u[k+'_stable'] for u in joint)
   out[k+'_stableMatched9']=sum(u[k+'_all9'] for u in stable)
  b.append(out)
write('mount_summary',b)
