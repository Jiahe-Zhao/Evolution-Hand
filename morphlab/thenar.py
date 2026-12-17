from morphlab import palm6 as p
from morphlab.palm6 import *
out=Path('results/thenar');out.mkdir(exist_ok=True);p.out=out
def make(arg):
 x,z,ang,roll=arg;n=f'x{x}z{z}a{ang}r{roll}'
 xml=ET.parse('results/t6palm/z44a0.xml')
 b=xml.find(".//body[@name='ulnar_thumb_cmc_base']")
 b.set('pos',f'{x/1000} .0131 {z/1000}')
 R=Rotation.from_quat(np.roll(np.fromstring(b.get('quat'),sep=' '),-1))
 b.set('quat',' '.join(map(str,np.roll((Rotation.from_euler('yx',[-ang,roll],degrees=True)*R).as_quat(),1))))
 m=mj.MjModel.from_xml_string(ET.tostring(xml.getroot(),encoding='unicode'));d=mj.MjData(m);mj.mj_forward(m,d)
 name='ulnar_link_1_0';j=m.body(name).id
 origin=np.array([x,13.1,z])*.001;v=d.geom_xpos[m.geom(name).id]-origin;v/=np.linalg.norm(v)
 center=origin+v*.008+np.array([0,.003,.001])
 B=d.xmat[j].reshape(3,3)
 local=B.T@(center-d.xpos[j]);axis=B.T@v
 ET.SubElement(xml.find(f".//body[@name='{name}']"),'geom',name='ulnar_thenar',type='ellipsoid',size='.012 .012 .024',pos=' '.join(map(str,local)),zaxis=' '.join(map(str,axis)),friction='.8 .005 .0001',solref='.008 1',gap='.0008')
 path=out/f'{n}.xml';xml.write(path);m=mj.MjModel.from_xml_path(str(path));mj.mj_saveModel(m,str(path.with_suffix('.mjb')))
 return test(n,m)
def test(n,m):
 d=mj.MjData(m);q=np.zeros(30)
 for a in range(0,20,5):q[a+2:a+5]=[1.1,1.35,.8775]
 peak=cnt=orig=0;trace=[];pairs=set()
 for s in range(800):
  d.ctrl[:]=q*min(s/550,1);mj.mj_step(m,d);hit=old=False
  for c in d.contact:
   if c.dist>=0:continue
   names=[m.geom(g).name for g in c.geom];peak=max(peak,-1000*c.dist)
   if any(k.startswith('ulnar') for k in names):hit=True;pairs.add('/'.join(names))
   if any(k.startswith('link_1_') for k in names):old=True
  cnt+=hit;orig+=old;trace.append(d.qpos.copy())
 np.save(out/f'{n}.npy',trace)
 return [n,100*d.qpos[:20].reshape(4,5)[:,2:].sum()/q[:20].sum(),cnt,orig,peak,' '.join(sorted(pairs))]
if __name__=='__main__':
 args=[(x,z,a,r) for x in [5,15] for z in [40,44,48] for a in [0,12,24,36,48] for r in [0,25,50]]
 with Pool(16) as pool:rows=pool.map(make,args)
 rows.insert(0,test('previous',mj.MjModel.from_binary_path('results/t6palm/z44a0.mjb')))
 with open(out/'curl.csv','w') as f:
  w=csv.writer(f);w.writerow('name curl_pct hit_ms original_ms peak_mm pairs'.split());w.writerows(rows)
 print(rows[0]);print([r[0] for r in rows if r[2]==0]);print(sorted(rows,key=lambda r:r[2])[:2])
