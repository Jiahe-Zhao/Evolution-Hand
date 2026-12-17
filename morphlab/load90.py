from morphlab.loadprep import *
import copy,sys
out=Path('results/load');out.mkdir(exist_ok=True)
def read(path):return list(csv.DictReader(open(path)))
rows=read(root/'adjusted.csv')+[r for r in read(root/'pilot.csv') if r['name']=='H00']
selected={}
for r in rows:
 if not int(r['passed']):continue
 key=(r['name'],r['shape'],int(r['mm']))
 score=int(r['palmMs']),-float(r['slip'])
 if key not in selected or score>selected[key][0]:selected[key]=(score,r['trial'])
jobs=[(*key,val[1]) for key,val in selected.items()]
modes=['control','weight','shear+','shear-','normal+','normal-','twist+','twist-','offset+','offset-']
levels=[.0625,.125,.25,.375,.5,.75,1,1.5,2,3,4]
def branch(m,base,pos,peak,mode,L,save=False):
 d=copy.copy(base);p0=d.qpos[25:28].copy();q0=d.qpos[28:].copy();force=np.zeros(6)
 sign=-1 if mode.endswith('-') else 1
 if mode=='weight':force[2]=-L
 if mode.startswith('shear'):force[0]=sign*L
 if mode.startswith('normal'):force[1]=sign*L
 if mode.startswith('twist'):force[5]=sign*L*.01
 if mode.startswith('offset'):force[2]=-L;force[4]=sign*.015*L
 slip=ang=shift=0;nf=5;thumb=palm=100;trace=[];w=np.zeros(6);reason='ok';dr=da=0
 for s in range(650):
  d.xfrc_applied[-1]=force*min((s+1)/150,1)
  mj.mj_step(m,d)
  u=d.qpos[25:28];q=d.qpos[28:]
  slip=max(slip,1000*np.linalg.norm(u-pos[:3]));shift=max(shift,1000*np.linalg.norm(u-p0))
  ang=max(ang,114.591559*np.arccos(min(1,abs(q@q0))))
  F=np.zeros(6)
  for j,c in enumerate(d.contact):
   if c.dist>=0:continue
   peak=max(peak,-1000*c.dist)
   if (save or s>=550) and 19 in c.geom:
    g=min(c.geom);mj.mj_contactForce(m,d,j,w);F[5 if g<16 and g%4==0 else g//4]+=w[0]
  if s==549:ref=d.qpos[25:].copy()
  if s>=550:
   nf=min(nf,int(sum(F[:4]>.01)));thumb=min(thumb,F[4]);palm=min(palm,F[5])
   dr=max(dr,1000*np.linalg.norm(u-ref[:3]));da=max(da,114.591559*np.arccos(min(1,abs(q@ref[3:]))))
  if save:trace.append([*d.qpos,*F,peak,shift,ang,*d.xfrc_applied[-1]])
  reason='depth' if peak>.8 else 'slip' if max(slip,shift)>10 else 'angle' if ang>15 else 'ok'
  if reason!='ok':break
 if reason=='ok':reason='drift' if dr>1 or da>3 else 'grip' if nf<2 or thumb<=.01 or palm<.05 else 'ok'
 return [mode,L,reason,s+1,peak,slip,shift,ang,*([dr,da,nf,thumb,palm] if s==649 else ['']*5)],trace
def work(job):
 result=[]
 for arg in alternatives(job):
  m,d,pos,peak=prepare(arg);assert m.geom_bodyid[19]==m.nbody-1
  row,_=branch(m,d,pos,peak,'control',0);result.append([*arg,*row])
  if row[2]=='ok':break
 else:return result
 for mode in modes[1:]:
  for L in levels:
   row,_=branch(m,d,pos,peak,mode,L);result.append([*arg,*row])
   if row[2]!='ok':break
 return result
def alternatives(job):
 rs=[r for r in rows if int(r['passed']) and (r['name'],r['shape'],int(r['mm']))==job[:3]]
 return [(*job[:3],r['trial']) for r in sorted(rs,key=lambda r:(-int(r['palmMs']),float(r['slip'])))]
def batch(group,name):
 with Pool(22) as pool,open(out/name,'w') as f:
  w=csv.writer(f);w.writerow('hand shape mm code mode level reason ms peak_mm absolute_mm relative_mm angle_deg drift_mm drift_deg digits thumb_N palm_N'.split())
  for rs in pool.imap(work,group):w.writerows(rs);f.flush()
if __name__=='__main__':batch(sorted(jobs,key=lambda j:j[0] not in hands),'loads.csv')
