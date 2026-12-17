import os
os.environ['MUJOCO_GL']='egl'
from morphlab.grid72 import *
out=root
from PIL import Image,ImageDraw,ImageFont
import matplotlib.font_manager as fm,subprocess
font=ImageFont.truetype(fm.findfont('DejaVu Sans'),19)
data=read(out/'verified.csv');hands=sys.argv[1:4];data=[next(r for r in data if r['name']==n) for n in hands]
def value(r):
 if r['task']=='disc':return (int(r['swap']),int(r['overlap']),float(r['supported']))
 t=r['task'];f=lambda k:float(r[k])
 stable=f('gap')<=5 and f('contacts')>=2 and f('drift')<3 and f('peak')<=.8
 return (int(r['passed']),stable,f('code')==0 if t=='swap' else f('tilt') if t=='flip' else abs(f('twist')) if t=='turn' else f('dx') if t=='out' else -f('dx'),-f('peak'))
def mark(scene,center,rot,radius):
 for v,c in [([0,0,1],[.05,.23,.7]),([0,0,-1],[1,.98,.8]),([1,0,0],[.15,.08,.07]),([0,1,0],[.15,.08,.07])]:
  g=scene.geoms[scene.ngeom];scene.ngeom+=1
  mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_SPHERE,np.full(3,radius*(.32 if v[2] else .15)),center+rot@v*radius*.94,np.eye(3).flatten(),np.array([*c,1],dtype='f'))
media=out/sys.argv[4];media.mkdir(exist_ok=True)
pr=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1140x732','-r','15','-i','-','-c:v','libx264','-crf','19','-pix_fmt','yuv420p',str(media/'dex.mp4')],stdin=subprocess.PIPE)
chosen=[]
with open(media/'video.csv','w') as f:
 w=csv.writer(f);w.writerow('hand task ms x_mm y_mm z_mm qw qx qy qz thumb_N index_N middle_N palm_N peakStep_mm total_N loss_ms'.split())
 for active,title in [('1','Disc reversal   /   equal search budget')]:
  task='disc';views=[];D=30
  for n,row in zip(hands,data):
   chosen.append(row)
   a=np.load(out/(n+'.npy'));m=disc(n);d=mj.MjData(m)
   m.vis.headlight.ambient[:]=.5;m.vis.headlight.diffuse[:]=.52
   for g in range(20):
    m.geom_rgba[g,:3]=[1,.52,.11] if g==19 else [.18,.72,.65] if g in [0,4,8,12] else [.6,.72,.85]
   ren=mj.Renderer(m,380,370);base=Rotation.from_quat(np.roll(a[0,28:32],-1)).inv()
   views.append((m,d,ren,a,base,row))
   loss=np.cumsum(a[:,32:51].sum(1)<.01)
   for i,b in enumerate(a):w.writerow([n,task,i+1,*b[25:28]*1000,*b[28:32],b[48:51].sum(),b[33:36].sum(),b[37:40].sum(),b[[32,36,40,44]].sum(),b[52],b[32:51].sum(),loss[i]])
  end=max(len(v[3]) for v in views)-1
  for s in [*[0]*10,*range(0,1000,10),*range(1000,end,26),*[end]*14]:
   im=Image.new('RGB',(1140,732),'#101c2c');pen=ImageDraw.Draw(im)
   def label(x,y,t,c='#edf5ff'):pen.text((x,y),t,fill=c,font=font,anchor='mm')
   label(570,26,f'P2    /    {title}     •     {D} mm    12 g     /     {s+1} ms')
   for j,(m,d,ren,a,base,row) in enumerate(views):
    x=190+380*j;k=min(s,len(a)-1);b=a[k];label(x,68,'S072  baseline' if hands[j]=='S072' else 'Span %+.0f%%   Radius %+.0f%%'%tuple([-5,-2,0,2,5][u] for u in grid[hands[j]]))
    d.qpos[:]=b[:32];mj.mj_forward(m,d);cam=mj.MjvCamera();mj.mjv_defaultCamera(cam)
    cam.azimuth=112;cam.elevation=-68 if D==30 else -62
    cam.lookat[:]=b[25:28];cam.distance=.173 if D==30 else .215
    ren.update_scene(d,camera=cam)
    R=(Rotation.from_quat(np.roll(b[28:32],-1))*base).as_matrix()
    if task=='disc':
     rot=d.geom_xmat[19].reshape(3,3)
     R[2,2]=rot[:,2]@base.inv().as_matrix()[:,2]
     for sign,col in [(1,[.1,.35,1,1]),(-1,[1,.96,.8,1])]:
      g=ren.scene.geoms[ren.scene.ngeom];ren.scene.ngeom+=1
      mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_CYLINDER,np.array([.012,.00015,0]),d.geom_xpos[19]+sign*.006*rot[:,2],rot.flatten(),np.array(col,dtype='f'))
    else:mark(ren.scene,d.geom_xpos[19],R,D/2000)
    im.paste(Image.fromarray(ren.render()),(x-185,95))
    force=a[:k+1,32:51].sum(1)
    label(x,499,'Peak %.1f N   /   Low force %d ms'%(force.max(),sum(force<.01)))
    val='Shift X %+.1f mm'%((b[25]-a[0,25])*1000) if D==50 else 'Tilt %.1f deg'%np.degrees(np.arccos(np.clip(R[2,2],-1,1))) if task in ['flip','disc'] else 'Twist %+.1f deg'%np.degrees(np.arctan2(R[1,0]-R[0,1],R[0,0]+R[1,1])) if task=='turn' else 'Index %.2f N   Middle %.2f N'%(b[33:36].sum(),b[37:40].sum())
    label(x,533,val,'#6edfcf')
    pen.rectangle((x-164,561,x+164,629),fill='#26394e')
    if k:
     for series,col in [(a[:,33:36].sum(1),'#e3ad65'),(a[:,37:40].sum(1),'#a6a7ff'),(a[:,48:51].sum(1),'#5cedc9')]:
      pen.line([(x-164+328*t/end,628-min(series[t]*45,66)) for t in range(0,k+1,6)],fill=col,width=2)
    if k==len(a)-1:label(x,658,'Stable %.1f deg / '%float(row['tilt'])+('150 PASS' if int(row['passed']) else '150 FAIL'), '#60eac2' if int(row['passed']) else '#ffaf6f')
    else:label(x,658,'Index to middle' if s<480 else 'Return + roll' if s<2340 else 'Step + settle')
   label(570,705,'Contact force 0–1.5 N (clipped)    |    Gold: index     Violet: middle     Green: thumb    |    End frame held')
   if s==end:im.save(media/f'{active}.jpg')
   pr.stdin.write(im.tobytes())
  for _,_,r,_,_,_ in views:r.close()
pr.stdin.close();assert pr.wait()==0
with open(media/'selected.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=data[0].keys());w.writeheader();w.writerows(chosen)
