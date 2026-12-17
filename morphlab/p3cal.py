from morphlab import p3fast as f
from morphlab.p3fast import *
from multiprocessing import Pool
def xyz(m,i):
 l=m.geom_dataid[i];v=m.mesh_vert[m.mesh_vertadr[l]:m.mesh_vertadr[l]+m.mesh_vertnum[l]]
 return v@rot(m.geom_quat[i]).T+m.geom_pos[i]
def run(n):
 g=list(json.load(open('results/stress128/'+n+'/report.json'))['genome'].values())
 t=evaluate((n,g))
 if not t['valid']:return dict(name=n,reason=t['reason'])
 m=I.screenmodel;b=mj.MjModel.from_binary_path('results/wrap/'+n+'/T5.mjb')
 us=np.random.default_rng(55).normal(size=(100,3));us/=np.linalg.norm(us,axis=1)[:,None]
 diff=1000*max(np.max(abs((xyz(m,i)@us.T).max(0)-(xyz(b,i)@us.T).max(0))) for i in range(19))
 I.screenmodel=b
 from morphlab.wrap import model
 P.model=W.model=model;P.get.cache_clear()
 ind=[I.simulate(n,j,0,False)[0] for j in ['single','async']]
 pinch=[P.run((n,j,k)) for j,k in zip(P.modes,[5,7,5,5])]
 wrap=[W.test((n,h,D,k)) for h,D,k in [('sphere',50,'f16'),('sphere',70,'f13'),('cylinder',50,'r26')]]
 t['name']=n;t['diffmm']=diff;t['posmm']=1000*np.max(abs(m.body_pos-b.body_pos));t['ipmm']=1000*np.max(abs(m.body_ipos-b.body_ipos))
 t['exactP']=[r[4] for r in pinch];t['exactW']=[r[5] for r in wrap];t['exactI']=[r['events'] for r in ind]
 print(n,round(diff,6),t['pin'],t['exactP'],t['wrap'],t['exactW'],flush=True)
 return t
if __name__=='__main__':
 import sys
 ns=['S000','S001','S002','S005','S016','S018','S027','S033','S034','S072','S105','S126'] if len(sys.argv)==1 else [r['name'] for r in json.load(open(out/'picks.json'))]
 with Pool(4) as pool:r=pool.map(run,ns)
 (out/('calibrate.json' if len(sys.argv)==1 else 'confirm.json')).write_text(json.dumps(r,default=lambda v:v.item()))
