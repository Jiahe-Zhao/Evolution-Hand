import os
os.environ['MUJOCO_GL']='egl'
from morphlab.close25 import *
import subprocess
n='CloseV3';setup(n,'25',54)
m,d,gs=D.prep((n,411))
a,e=D.run(m,d,gs,np.zeros(3),np.array([-.014,-.007,0]),340)
M=e.M
M.vis.headlight.ambient[:]=.5;M.vis.headlight.diffuse[:]=.55
for g in range(20):M.geom_rgba[g,:3]=[1,.48,.09] if g==19 else [.23,.82,.76] if 1<=g<=3 else [.4,.58,1] if 5<=g<=7 else [.91,.91,.92] if g>=16 else [.4,.48,.61]
M.vis.global_.offwidth=720;M.vis.global_.offheight=540
ren=mj.Renderer(M,540,720);cam=mj.MjvCamera();mj.mjv_defaultCamera(cam);cam.azimuth=234;cam.elevation=8;cam.distance=.192;cam.lookat[:]=e.qpos[25:28]+[.006,0,0]
b=mj.MjData(M)
for mode in ['index','handoff']:
 tr,qs=simulate(m,e,mode,pars[2]);r=D.record(n,'out',411,'0r',tr,e.qpos[25:],540,save=False);print(mode,r,flush=True)
 assert len(qs)==540 and r['passed']==int(mode=='handoff')
 np.savetxt(out/(mode+'.csv'),np.c_[np.arange(1,541),1000*(qs[:,25]-e.qpos[25]),tr[:,[50,35,39]],tr[:,[32,36,40,44]].sum(1),tr[:,52]],delimiter=',',header='ms,x_mm,thumb_N,index_N,middle_N,palm_N,depth_mm',comments='')
 np.save(out/(mode+'.npy'),qs)
 pr=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','720x540','-r','25','-i','-','-threads','4','-c:v','libx264','-crf','14','-pix_fmt','yuv420p',str(out/(mode+'.mp4'))],stdin=subprocess.PIPE)
 for q in qs[2::3]:
  b.qpos[:]=q;mj.mj_forward(M,b);ren.update_scene(b,camera=cam)
  scene=ren.scene
  for v in np.vstack((np.eye(3),-np.eye(3))):
   g=scene.geoms[scene.ngeom];scene.ngeom+=1
   mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_SPHERE,np.full(3,.003),b.geom_xpos[19]+b.geom_xmat[19].reshape(3,3)@v*.0258,np.eye(3).flatten(),np.array([.9,.95,1,1],dtype='f'))
  pr.stdin.write(ren.render().tobytes())
 pr.stdin.close();assert not pr.wait()
ren.close()
