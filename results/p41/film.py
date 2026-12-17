from p41 import *
from PIL import Image,ImageDraw,ImageFont
import subprocess,sys
from functools import lru_cache
@lru_cache(None)
def font(n):return ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',n)
def tile(name,frames):
 x=ET.parse(out/(name+'.xml')).getroot()
 x.find('worldbody/body').set('quat','.70710678 .70710678 0 0')
 vis=ET.SubElement(x,'visual')
 ET.SubElement(vis,'global',orthographic='true',fovy='.190')
 ET.SubElement(vis,'headlight',ambient='.48 .48 .48',diffuse='.65 .65 .65',specular='.2 .2 .2')
 m=mj.MjModel.from_xml_string(ET.tostring(x,encoding='unicode'));d=mj.MjData(m)
 cam=mj.MjvCamera();cam.lookat[:]=[.055,-.021,.030];cam.distance=.42;cam.azimuth=107;cam.elevation=-51
 a=np.load(out/(name+'.npy'))
 with mj.Renderer(m,height=226,width=352) as r:
  for i in frames:
   cam.elevation=-27 if i>=225 else -53;cam.azimuth=109 if i<225 else 119
   d.qpos[:]=a[i,:-1];mj.mj_forward(m,d);r.update_scene(d,camera=cam)
   im=r.render();
   if im[[0,-1]].any() or im[:,[0,-1]].any(): print('edge',name,i,flush=True)
   im[np.all(im==0,axis=2)]=[18,32,47]
   Image.fromarray(im).save(f'tiles/{name}_{i}.png',compress_level=1)
def frame(i):
 im=Image.new('RGB',(1920,1140),'#0b1623');draw=ImageDraw.Draw(im)
 def text(x,y,t,n=26,c='#ecf4ff'):draw.text((x,y),t,font=font(n),fill=c,anchor='mm')
 k=i//75
 text(268,49,'P4.1    /    20 种手部结构',35)
 for j,n in enumerate(['屈伸','侧摆','拇指对指','握拳尝试']):text(755+225*j,50,n,30,'#4ce0c9' if j==k else '#8397ac')
 text(1760,49,f'{i/25:05.2f} s',26)
 for f in range(2,7):
  x=109+(f-2)*361
  text(x+176,117,f'{f} 指',28)
  for s in range(1,5):
   y=148+(s-1)*234;name=f'H{f}{s}'
   im.paste(Image.open(f'tiles/{name}_{i}.png'),(x,y))
   text(x+36,y+24,name,19,'#95b0c9')
   if f==2:text(54,y+112,f'{s} 节',25)
 text(960,1108,'橙色为对置拇指     /     青色为普通指末节     /     行号仅统计普通指的活动指段     /     同步仿真  1×',24,'#b1c5da')
 return im
if __name__=='__main__':
 Path('tiles').mkdir(exist_ok=True);test='test' in sys.argv
 for f in range(2,7):
  for s in range(1,5):tile(f'H{f}{s}',[0,185,260] if test else range(300))
 if test:
  for i in [0,185,260]:frame(i).save(f'view{i}.png')
 else:
  p=subprocess.Popen('ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s 1920x1140 -r 25 -i - -c:v libx264 -preset fast -crf 17 -pix_fmt yuv420p -movflags +faststart P41.mp4'.split(),stdin=subprocess.PIPE)
  for i in range(300):p.stdin.write(frame(i).tobytes())
  p.stdin.close();assert p.wait()==0
