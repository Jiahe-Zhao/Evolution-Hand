"""Replay real first attempts. Geometry sizes are stock, transforms come from each edited model."""
from movie_topology import *
from bench_structure import build,V,WORK
from server import frame
from retry import attempts
from audit_structure import load
from PIL import ImageDraw
from threading import Thread

def panel(page,key,case):
    v=V[key];i=case-1;h=v.hand;c=config(h,'E')
    m,o,b,_=build(key,i)
    if v.sync:o['_sync_pairs']=b[:,-2:]
    q,_,remaining=calibrate(m,o);assert not remaining
    o['pregrasp']=q.tolist();frames=[]
    def record(t,d,force):frames.append(frame(t,d,force))
    t=attempts(dict(c,_hand=h,tries=1),m,o,i,False,lambda k:(record,lambda:None))['attempts'][0]
    assert json.loads(dump(t))==load(key,i)['attempts'][0]
    parts=geometry(dict(c,sample=i))['parts']
    page.evaluate('p=>loadParts(p)',json.loads(dump(parts)))
    shots=[Image.open(io.BytesIO(base64.b64decode(page.evaluate('p=>shot(p)',f[2])))).convert('RGB') for f in frames[::4]]
    return key,t,shots

scenes=[
 ('01   力矩上限',9,['H54','five_low','H64','six_match'],['五指原版','五指降至六指单轴上限','六指原版','六指升至五指单轴上限']),
 ('02   累计屈曲与联动',9,['H53','H54','four_short','four_link'],['三节  4.5 rad','四节  4.5 rad','四节  3.0 rad','四节  4.5 rad  末两节联动']),
 ('03   拇指根部安装',3,['H54','dz+','rz+','rz-'],['原版','沿掌宽 +4 mm','绕掌宽轴 +7.5°','绕掌宽轴 −7.5°']),
 ('04   同样安装，换一块石头',9,['H54','dz+','rz+','rz-'],['原版','沿掌宽 +4 mm','绕掌宽轴 +7.5°','绕掌宽轴 −7.5°'])]
def run():
 server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
 Thread(target=server.serve_forever,daemon=True).start()
 with sync_playwright() as pw:
  browser=pw.chromium.launch(channel='chrome',args=['--enable-unsafe-swiftshader'])
  page=browser.new_page();page.goto('http://127.0.0.1:%s/README.md'%server.server_port)
  page.evaluate(JS)
  proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1600x1000','-r','25','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','16','-movflags','+faststart','structure/paired.mp4'],stdin=subprocess.PIPE)
  for title,case,keys,labels in scenes:
    print(title,case,flush=True)
    panels=[panel(page,key,case) for key in keys]
    for n in range(69):
     im=Image.new('RGB',(1600,1000),'#0b1420');d=ImageDraw.Draw(im)
     def text(x,y,t,size=24,c='#e8f0fb'):d.text((x,y),t,font=font(size),fill=c)
     text(34,23,f'{title}    /    石块 {case:02d} · 首抓',32)
     text(1065,28,'1×   700 ms 撤托     '+(f'{n*40} ms' if n<30 else '九项复验结果'),24,'#abc1d6')
     for k,(key,t,shots) in enumerate(panels):
      x=18+791*(k%2);y=82+454*(k//2);col=['#9abeff','#63e7be'][k%2]
      d.rounded_rectangle((x,y,x+772,y+437),18,fill='#162538')
      pic=shots[min(n,len(shots)-1)]
      im.paste(pic,(x+4,y+53))
      text(x+23,y+16,V[key].hand+'    /    '+labels[k],26,col)
      text(x+480,y+88,('总上限 %.2f N·m'%load(key,case-1)['torque']),23)
      text(x+480,y+132,'夹紧倍率  ×%.2f'%t['gain'],22,'#b9cde2')
      if n*40>t['stop']:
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
