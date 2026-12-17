from common import *
def choose(score,ix):
 # score dimensions are candidates x cases. Slice same cases for every candidate.
 all9,held,work,slip=score
 n=all9[:,ix].sum(2);s=held[:,ix].sum(2)
 import warnings
 with warnings.catch_warnings():
  warnings.simplefilter('ignore',RuntimeWarning)
  q=[np.nan_to_num(np.nanmedian(v[:,ix],axis=2),nan=1e6) for v in [work,slip]]
 return np.lexsort((q[1],q[0],-s,-n),axis=0)[0]
def adapt(score,block,names):
 n=np.full((3,len(block)),8);x=score[0][:,block[:,:8]].sum(2)
 s=score[1][:,block[:,:8]].sum(2);idx=np.arange(len(block))
 mask=np.zeros((3,len(block),20),bool);mask[:,:,:8]=True
 for j in range(8,20,4):
  m=(x+.5)/(n+1);w=np.sqrt(x*(1-x/n)+.25)/(n+1)
  cut=np.sort(m,axis=0)[1:].mean(0)
  pick=np.lexsort((np.broadcast_to(np.argsort(np.argsort(names))[:,None],m.shape),-n,w,w-abs(m-cut)),axis=0)[-1]
  mask[pick,idx,j:j+4]=True
  n[pick,idx]+=4;x[pick,idx]+=score[0][pick[:,None],block[:,j:j+4]].sum(1)
  s[pick,idx]+=score[1][pick[:,None],block[:,j:j+4]].sum(1)
 import warnings
 with warnings.catch_warnings():
  warnings.simplefilter('ignore',RuntimeWarning)
  work,slip=[np.nan_to_num(np.nanmedian(np.where(mask,a[:,block],np.nan),axis=2),nan=1e6) for a in score[2:]]
 low=lambda x:(x+.5-np.sqrt(x*(1-x/n)+.25))/(n+1)
 return np.lexsort((slip,work,-low(s),-low(x)),axis=0)[0]
def run():
 A=[];N=500
 for r in R:
  bank=raw(r,7);rng=np.random.default_rng([3414,r])
  order=np.argsort(rng.uniform(size=(N,4,12)),axis=2)+12*np.arange(4)[None,:,None]
  block=[order[:,:,j:j+5].transpose(0,2,1).reshape(N,20) for j in (0,5)]
  for s,t in itertools.product('ABCD',T):
   v=[z for z in bank if z['side']==s and z['t']==t];names=[z['name'] for z in rows(r,7) if z['side']==s and z['t']==t]
   a=[sorted([z for z in v if z['name']==n],key=lambda z:(z['h'],z['i'])) for n in names]
   assert len(a)==3 and all(len(m)==48 for m in a)
   score=[np.array([[x[k] if x['stable'] or k in ['stable','all9'] else np.nan for x in m] for m in a]) for k in ['all9','stable','total_mJ','slip']]
   y=score[0][:,order[:,:,10:].reshape(N,8)].mean(2)
   out=dict(rep=r,t=t,side=s)
   for method,choice in [('fixed',[choose(score,b[:,:12]) for b in block]),('adaptive',[adapt(score,b,names) for b in block]),('half',[choose(score,order[:,:,j:j+6].reshape(N,24)) for j in (0,6)])]:
    out[method+'_agree']=np.mean(choice[0]==choice[1])
    if method!='half':out[method+'_heldout']=np.mean([y[c,np.arange(N)] for c in choice])
   A.append(out)
 put('reliability',A)
 for metric in ['agree','heldout']:
  d=np.array([[np.mean([a[m+'_'+metric] for a in A if a['rep']==r]) for r in R] for m in ('fixed','adaptive')])*100
  print(metric,d.mean(1),stats(d[1]-d[0]))
if __name__=='__main__':run()
