from morphlab.thenar import *
out=Path('results/rest6');out.mkdir(exist_ok=True);p.out=out
def create(args):
 x,z,s,h,t=args;n=f'x{x}z{z}s{s}h{h}t{t}'
 xml=ET.parse(f'results/thenar/x{x}z{z}a0r0.xml');b=xml.find(".//body[@name='ulnar_thumb_cmc_base']")
 for v in [s,h,t]:
  j=b.find('joint');axis=np.fromstring(j.get('axis'),sep=' ');R=Rotation.from_quat(np.roll(np.fromstring(b.get('quat'),sep=' '),-1))
  b.set('quat',' '.join(map(str,np.roll((R*Rotation.from_rotvec(axis*v)).as_quat(),1))))
  j.set('range',' '.join(map(str,np.fromstring(j.get('range'),sep=' ')-v)));b=b.find('body')
 path=out/f'{n}.xml';xml.write(path);m=mj.MjModel.from_xml_path(str(path));mj.mj_saveModel(m,str(path.with_suffix('.mjb')))
 import morphlab.thenar as th
 th.out=out
 return test(n,m)
if __name__=='__main__':
 with Pool(20) as pool:
  rows=pool.map(create,[(x,z,s,h,t) for x in [5,15] for z in [40,44,48] for s in [-.5,-.62,-.68] for h,t in [(0,0),(-.15,-1),(.35,1),(.2,.6)]])
  with open(out/'all.csv','w') as f:csv.writer(f).writerows(rows)
  ns=[r[0] for r in rows if r[2]==0 and r[4]<=.8]
  with open(out/'ik.csv','w') as f:
   for rs in pool.imap(p.worker,[(n,i) for n in ns for i in range(4)]):
    csv.writer(f).writerows(rs);f.flush()
