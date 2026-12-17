from morphlab.prewrap import *
import morphlab.prewrap as base
src=src.replace('s==679','s==599').replace('680<=s<1000','600<=s<1000').replace('  if 680<=s<720:', '''  if 600<=s<700 and F[4]<.12 and not any(19 not in c.geom and max(c.geom)>=16 and c.dist<-.00008 for c in d.contact):
   cmd[20:]+=v/max(np.linalg.norm(v),1e-10)*.0015
   cmd[20:]=np.clip(cmd[20:],*m.jnt_range[20:25].T)
  if 680<=s<720:''')
exec(src,vars(W))
if __name__=='__main__':
 ks=[k for k in B if k[0].endswith(('01','20'))]
 base.run('prehold',ks,[(0,0,0.),(0,8,0.),(8,-8,.25)])
