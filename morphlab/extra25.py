from morphlab.arch25 import *
s=s.replace("variant(n,70 if n=='LH0020' else 50,case,t)","variant(n,70 if n=='LH0020' else 50,'base' if case=='sync' else 'side',t)").replace('  d.ctrl[:]=','''  if case in ['neutral','feed']:offset[ix[25:]]=0
  if case=='neutral':delta[ix[25:]]=0
  if case=='sync':
   u=np.array([.4,.6,.8,1.]);offset[:20:5]=u*(u@offset[:20:5])/(u@u)
  d.ctrl[:]=''')
exec(s)
if __name__=='__main__':
 plans=json.load(open('results/palmtest/20/plans.json'))
 with Pool(20) as pool,open(dst/'extra.csv','w') as z:
  w=csv.writer(z);w.writerow(next(csv.reader(open(dst/'results.csv'))))
  for r in pool.imap(run,[(a,mode) for mode in ['neutral','feed','sync'] for a in plans]):w.writerow(r);z.flush()
