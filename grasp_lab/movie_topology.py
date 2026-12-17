"""Rerun and verify selected physical traces before drawing with local Three.js."""
from bench_topology import *
from server import evaluate,geometry
from PIL import Image,ImageDraw,ImageFont
from playwright.sync_api import sync_playwright
import sys,io,base64,subprocess,functools
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from threading import Thread
class Handler(SimpleHTTPRequestHandler):
 def log_message(self,*a):pass

@functools.lru_cache(None)
def font(n):
 return ImageFont.truetype(os.getenv('CJK_FONT','/System/Library/Fonts/STHeiti Medium.ttc'),n)
@functools.lru_cache(None)
def replay(h,case,arm):
 i=case-1
 # Rerun exactly the same resets, including failed attempts before the shown one.
 c=config(h,arm)
 chunks=[]
 def collect(x):
  if isinstance(x,dict):chunks.append([])
  else:chunks[-1].append(x)
 a=evaluate(c,h,i,False,live=collect)['attempts']
 b=json.loads((OUT/f'{h}_{i:02}.json').read_text())['EF'.index(arm)]['attempts']
 assert json.loads(dump(a))==b,(h,case,arm)
 return json.loads(dump(geometry(dict(c,sample=i))['parts'])),chunks,b

JS="""async () => {
 const T=await import('/node_modules/three/build/three.module.js')
 const scene=new T.Scene(),cam=new T.OrthographicCamera(-139,139,100,-100,.1,1200),root=new T.Group()
 const renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true})
 renderer.setSize(500,360);renderer.setClearColor(0x162538)
 scene.add(root,new T.HemisphereLight(0xeef9ff,0x8ca3bf,1.6))
 for(let [x,y,z,k] of [[100,200,80,2],[-50,-100,-90,2]]){let l=new T.DirectionalLight(0xffffff,k);l.position.set(x,y,z);scene.add(l)}
 cam.position.set(-90,240,128);cam.up.set(1,0,0);cam.lookAt(0,0,0);root.rotation.set(0,-.38,0)
 window.loadParts=parts=>{
 root.children.forEach(x=>{x.geometry.dispose();x.material.dispose()});root.clear()
 parts.forEach(({type,size:[a,l,z],vertices,faces},i)=>{
 let g
 if(type===7){g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(vertices.flat(),3));g.setIndex(faces.flat());g=g.toNonIndexed();g.computeVertexNormals()}
 else g=type===6?new T.BoxGeometry(2*a,2*l,2*z):type===2?new T.SphereGeometry(a): (type===3?new T.CapsuleGeometry(a,l*2,10,24):new T.CylinderGeometry(a,a,l*2,48)).rotateX(Math.PI/2)
 root.add(new T.Mesh(g,new T.MeshStandardMaterial({color:i===parts.length-1?0xf19842:type===6?0x4bbba9:0xd4e2ef,roughness:.51,metalness:.24,side:T.DoubleSide})))})}
 window.shot=parts=>{parts.forEach(([x,y,z,...r],k)=>{let m=root.children[k];m.position.set(x-52,y-13,z-10)
 m.setRotationFromMatrix(new T.Matrix4().set(...r.slice(0,3),0,...r.slice(3,6),0,...r.slice(6),0,0,0,0,1))})
 renderer.render(scene,cam);return renderer.domElement.toDataURL().split(',')[1]}
}"""
def render(p,episode,arm,trial):
 h,case=episode
 parts,clips,rows=replay(h,case,arm)
 j=min(trial,len(clips))-1
 frames=clips[j]
 p.evaluate('p=>loadParts(p)',parts)
 shots=[Image.open(io.BytesIO(base64.b64decode(p.evaluate('p=>shot(p)',f[2])))).convert('RGB') for f in frames[::4]]
 return h,case,arm,rows[j],shots,j+1<trial

def run():
 server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
 Thread(target=server.serve_forever,daemon=True).start()
 with sync_playwright() as pw:
  browser=pw.chromium.launch(channel='chrome',args=['--enable-unsafe-swiftshader'])
  page=browser.new_page();page.goto('http://127.0.0.1:%s/README.md'%server.server_port)
  page.evaluate(JS)
  proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1600x1000','-r','25','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','16','-movflags','+faststart','topology/paired.mp4'],stdin=subprocess.PIPE)
  for pair,count in [([('H53',5),('H54',5)],3),([('H44',9),('H53',10)],2)]:
   for trial in range(1,count+1):
    print(pair,trial,flush=True)
    panels=[render(page,a,arm,trial) for a in pair for arm in 'EF']
    for n in range(69):
     im=Image.new('RGB',(1600,1000),'#0b1420');d=ImageDraw.Draw(im)
     def text(x,y,t,size=24,c='#e8f0fb'):d.text((x,y),t,font=font(size),fill=c)
     text(34,23,'第 %d 次抓取    /    每次恢复到相同初态'%trial,32)
     text(1065,28,'1×   700 ms 撤托     '+(f'{n*40} ms' if n<30 else '九项复验结果'),24,'#abc1d6')
     for k,(h,case,arm,t,shots,done) in enumerate(panels):
      x=18+791*(k%2);y=82+454*(k//2);col=['#9abeff','#63e7be'][k%2]
      d.rounded_rectangle((x,y,x+772,y+437),18,fill='#162538')
      pic=shots[-1 if done else min(n,len(shots)-1)]
      im.paste(pic,(x+4,y+53))
      text(x+23,y+16,f'{h}    石块 {case:02d}    /    '+('E   原始分阶段' if arm=='E' else 'F   自适应'),26,col)
      text(x+480,y+88,('上次通过 · 定格' if done else t['action']),23)
      text(x+480,y+132,'夹紧倍率  ×%.2f'%t['gain'],22,'#b9cde2')
      if done or n*40>t['stop']:
       text(x+480,y+194,t['reason'],23,'#64e2bd' if t['all9'] else '#ffbf86')
       text(x+480,y+238,'抗扰    '+(str(t['mask'].count('1'))+' / 9' if t['stable'] else '未执行'),22)
       text(x+480,y+284,'滑移    %.2f mm'%t['slip'],21)
       text(x+480,y+322,'穿透    %.3f mm'%t['depth'],21)
       if t['stable']:
        for j,v in enumerate(t['mask']):d.rounded_rectangle((x+480+27*j,y+375,x+501+27*j,y+387),3,fill='#58d9b4' if v=='1' else '#ee766e')
     proc.stdin.write(im.tobytes())
  proc.stdin.close();assert proc.wait()==0
 server.shutdown()
if __name__=='__main__':run()
