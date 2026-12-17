import os,subprocess
os.environ['MUJOCO_GL']='egl'
from morphlab.p26dyn import *
rows=[r for file in ['main200','topo200'] for r in csv.DictReader(open(out/(file+'.csv'))) if r['res']=='equal' and r['mode']=='B']
O=json.load(open(out/'2603.json'));clips=[]
for h in shapes:
 def pick(i):return sorted([r for r in rows if r['shape']==h and int(r['i'])==i],key=lambda r:r['t'])
 def score(i):
  a=pick(i);win=sum(int(r['ok']) for r in a);hold=sum(r['reason']!='drop' for r in a)
  return (win>0,win,hold==2,hold,min(int(r['free_ms']) for r in a))
 i=max([i for i in range(200) if all(int(r['valid']) for r in pick(i))],key=score)
 o=next(o for o in O if o['shape']==h and o['i']==i);views=[]
 for z in pick(i):
  t=int(z['t']);m,d=scene(t,o,'equal');A=[];row=sim(m,d,t,o,plan(*scene(t,o,'native'),t,o),A)
  assert row['reason']==z['reason'] and abs(row['slip']-float(z['slip']))<1e-6
  print(h,i,t,row['reason'],len(A));clips.append(z)
  m.vis.headlight.ambient[:]=.55;m.vis.headlight.diffuse[:]=.5
  n,gp,_,_=roles(m,t)
  for g,j in enumerate(gp):
   m.geom_rgba[g,:3]=[.12,.79,.67] if n<=j<t else [.58,.72,.93]
   if m.geom(g).name=='ulnar_thenar':m.geom_rgba[g,3]=0
  m.geom_rgba[-1,:3]=[1,.57,.13]
  r=mj.Renderer(m,432,432);cam=mj.MjvCamera();mj.mjv_defaultCamera(cam);cam.lookat[:]=[.054,.028,.011];cam.azimuth=222;cam.elevation=-20;cam.distance=.27
  views.append((m,d,r,A,cam))
 pr=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1296x432','-r','25','-i','-','-threads','3','-c:v','libx264','-crf','14','-pix_fmt','yuv420p',str(out/(h+'.mp4'))],stdin=subprocess.PIPE)
 for s in range(11,1200,12):
  pix=[]
  for m,d,r,A,cam in views:
   d.qpos[:]=A[min(s,len(A)-1)];mj.mj_forward(m,d);r.update_scene(d,camera=cam);pix.append(r.render())
  pr.stdin.write(np.hstack(pix).tobytes())
 pr.stdin.close();assert pr.wait()==0
 for _,_,r,_,_ in views:r.close()
write('clips',clips)
