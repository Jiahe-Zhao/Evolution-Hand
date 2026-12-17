from morphlab.cross import *
src=inspect.getsource(D.job)
src=src.replace("    if back['passed']:break\n elif task"," elif task")
assert src.count("if back['passed']:break")==1
exec(src,vars(D))
if __name__=='__main__':
 jobs=[]
 for n in names:
  H.passed=[r for r in H.read(out/'pinch.csv') if r['policy']=='25']
  cases=[a[1:] for a in D.jobs([n])]+[('in',i) for i in range(24,34)]
  jobs.extend((n,x,'dex',j) for x in policies for j in cases)
 batch('balanced',jobs)
