from morphlab.inhand import *
from morphlab.wrap import ET,put
import sys
out=folder/'forcep2';out.mkdir(exist_ok=True)
pilot=['H00','S072','S027','S095']
names=[r['name'] for r in read('results/inhand/budget/byhand.csv')]
tasks=['fragile','press','load']
def write(p,a):
 with open(out/p,'w') as f:
  w=csv.DictWriter(f,fieldnames=a[0]);w.writeheader();w.writerows(a)
@lru_cache(None)
def plate(n):
 xml=ET.parse(f'results/wrap/{n}/T5.xml')
 xml.find('compiler').set('inertiafromgeom','auto');b=put(xml.find('worldbody'),'body',name='plate',pos=[0,0,0])
 put(b,'joint',type='slide',axis=[0,1,0])
 put(b,'geom',mass=.15,type='box',size=[.021,.003,.009],friction=[.8,.005,.0001],solref=[.024,1])
 return mj.MjModel.from_xml_string(ET.tostring(xml.getroot(),encoding='unicode'))
@lru_cache(None)
def startpose(n,t,k):
 if t=='press':
  m=copy.copy(plate(n));d=mj.MjData(m);d.qpos[[2,3,4]]=[.22,.14,.091];d.qpos[20]=[-.42,0,.42][k];d.qpos[1]=-min(m.jnt_range[1,1],.04);mj.mj_forward(m,d)
  p=d.geom_xpos[3].copy();m.body_pos[-1]=p+[0,.03,0];mj.mj_forward(m,d)
  m.body_pos[-1,1]+=.002-mj.mj_geomDistance(m,d,3,19,.1,None)
  ini=np.r_[d.qpos[:25],m.body_pos[-1],1.,0,0,0];gs=[3]
 else:
  m,_=get(n);ini,_,gs=plan(n,'pad' if k<3 else 'tip',[6,110,111,105,11,8][k]);d=mj.MjData(m);d.qpos[:]=ini
 mj.mj_forward(m,d);dirs=[]
 for g,(sl,J,u,gap) in zip(gs,vecs(m,d,gs)):
  if t=='press':u=np.array([0.,1.,0.])
  v=J.T@u;dirs.append((sl,v/(v@v+1e-8)))
 return m,ini,gs,dirs
def sim(n,t,i,val=False,save=False,freeze=False):
 press=t=='press';frag=t=='fragile';k=i//(4 if press else 2)
 m,ini,gs,dirs=startpose(n,t,k);d=mj.MjData(m);d.qpos[:25]=ini[:25];d.ctrl[:]=ini[:25]
 gain=([.10,.2,.35,.50][i%4] if press else [.025,.09][i%2])*.001
 N=1500 if not frag else 1050
 time=np.arange(N);w=np.zeros(N)
 if press:w[400:]=(.0025 if val else .002)*np.sin((time[400:]-400)*2*np.pi/(550 if val else 730))
 if t=='load':w=np.interp(time,[0,450,620,850,1020,1200,1350,1500],[0,0,.35,.35,.08,.08,0,0] if not val else [0,0,.18,.18,.35,.35,0,0])
 F=np.zeros(20);tr=[];bias=np.zeros(len(gs));cmd=d.ctrl.copy();h=300 if frag and val else 350;err=0
 for s in range(N):
  if press:
   d.xfrc_applied[-1,1]=5000*(w[s]-d.qpos[25])-50*d.qvel[25]
  else:
   if s<h:d.qpos[25:]=ini[25:];d.qvel[25:]=0
   d.xfrc_applied[-1,2]=-w[s]
  aim=.5 if press else (.36) if frag else .62+1.1*w[s]
  if s%(1 if press else 4)==0 and (not freeze or s<(400 if press else h if frag else 450)):
   for j,(sl,v) in enumerate(dirs):
    delta=np.clip((aim-F[gs[j]])*gain,-.00012,.0001)
    bias[j]=min(.008,bias[j]+delta)
    d.ctrl[sl]=np.clip(cmd[sl]+v*(bias[j]+(d.qpos[25]+.018*d.qvel[25] if press else 0)),*m.jnt_range[sl].T)
  mj.mj_step(m,d);F,peak=contact(m,d)
  shift=0 if press else np.linalg.norm(d.qpos[25:28]-ini[25:28])*1000
  angle=0 if press else 114.59156*np.arccos(min(1,abs(d.qpos[28:]@ini[28:])))
  tr.append([*d.qpos[:25],*(np.r_[d.qpos[25],np.zeros(6)] if press else d.qpos[25:]),*F[:19],peak,shift,angle,w[s],aim,*d.ctrl])
  if peak>.8 or shift>10:break
 a=np.array(tr);ff=a[:,32:51];total=ff.sum(1);begin=400 if press else h;q=a[begin:];z=ff[begin:];meas=z[:,gs].min(1) if len(q) else np.array([0.])
 drift=0 if press else np.linalg.norm(a[-100:,25:28]-a[-1,25:28],axis=1).max()*1000
 maximum=total.max();slip=max(a[:,52]);rot=max(a[:,53]);pen=max(a[:,51])
 coverage=(meas>.01).mean();rmse=np.sqrt(np.mean((meas-(q[:,55] if len(q) else .5))**2));band=(abs(meas-.5)<=.1).mean()
 late=total[-100:].min();other=(total-ff[:,gs].sum(1)).max()
 ok=len(a)==N and pen<=.8
 if press:ok=ok and rmse<=.10 and band>=.9 and maximum<=1.5 and other<=.01
 else:ok=ok and slip<=5 and rot<=15 and coverage>=.95 and meas[-100:].min()>.01 and drift<=1 and (not frag or maximum<=1.5)
 row=dict(name=n,task=t,profile=i,passed=int(ok),ms=len(a),peak_N=maximum,pen_mm=pen,slip_mm=slip,angle_deg=rot,drift_mm=drift,coverage=coverage,rmse=rmse,band=band,other_N=other,mean_force=meas.mean())
 if save:np.save(out/f'{n}_{t}.npy',a)
 return row
def job(arg):
 n,t=arg;rows=[sim(n,t,i) for i in range(12)]
 def score(r):
  return (r['passed'],r['ms'],r['coverage'], -r['rmse'] if t=='press' else -r['slip_mm']-.4*r['peak_N']-.02*r['angle_deg'])
 b=max(rows,key=score)
 return rows,sim(n,t,b['profile'],True,n in pilot)
if __name__=='__main__':
 tag=sys.argv[1];group=pilot if tag=='pilot' else [n for n in names if n not in pilot]
 with Pool(22) as pool:
  a=[];b=[]
  for rows,v in pool.imap_unordered(job,[(n,t) for n in group for t in tasks]):
   a.extend(rows);b.append(v)
   if tag=='pilot':print(v['name'],v['task'],v['profile'],v['passed'],*[round(float(v[k]),3) for k in ['ms','peak_N','slip_mm','angle_deg','coverage','rmse','band','other_N']])
 write(tag+'_search.csv',a);write(tag+'_valid.csv',b)
