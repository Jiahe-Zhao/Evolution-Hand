from common import *
def trace():
 v=[];leaders=[]
 for r in R:
  for k in range(1,7):
   if not Path(f'archive{r}_{k}.csv').exists():continue
   last=arc(r,k-1);cur=arc(r,k)
   for t,s in itertools.product(T,'ER'):
    def sub(A):return [a for a in A if a['side']==s and a['t']==t]
    old=sub(last);now=sub(cur);leader=next(z for z in old if z['role']=='leader')
    newlead=next(z for z in now if z['role']=='leader')
    recall=next(z for z in old if z['role']=='recall')
    x=[a for a in rows(r,k) if a['side']==s and a['t']==t]
    one=win(x)
    prior=next((z for z in old if z['name']==newlead['name']),None)
    leaders.append(dict(rep=r,stage=k,t=t,side=s,name=newlead['name'],born=newlead['born'],role='new' if not prior else prior['role'],remains=int(leader['name']==newlead['name']),instant=int(one['name']==newlead['name']),returned=int(recall['name']==newlead['name'] and k>1),observations=newlead['trials']))
    for a in x:
     prev=next((z for z in old if z['name']==a['name']),None)
     if prev:
      v.append(dict(rep=r,stage=k,t=t,side=s,name=a['name'],role=prev['role'],gap=k-prev['last']-1,prev9=prev['success']/prev['trials'],current9=a['all9']/16))
 put('leaders',leaders);put('history',v)
 print('leader updates',len(leaders),Counter(z['role'] for z in leaders),'different from one bank',sum(1-z['instant'] for z in leaders),'recall to lead',sum(z['returned'] for z in leaders))
 for s in ['leader','recall']:
  q=[z for z in v if z['role']==s];print(s,len(q),np.mean([z['prev9'] for z in q]),np.mean([z['current9'] for z in q]))
if __name__=='__main__':trace()
