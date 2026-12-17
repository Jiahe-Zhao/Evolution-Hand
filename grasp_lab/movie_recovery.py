from playwright.sync_api import sync_playwright
from PIL import Image,ImageDraw,ImageFont
import base64,io,subprocess,json,gzip,sys
from check_recovery import arms,labels,H
start=int((H/"index").read_text())
font=lambda n:ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc',n)
with sync_playwright() as p:
 b=p.chromium.launch(channel='chrome',args=['--enable-unsafe-swiftshader'])
 a=b.new_page(viewport={'width':1440,'height':1040});a.set_default_timeout(10000);errors=[];a.on('pageerror',lambda e:errors.append(e));a.goto('http://127.0.0.1:8765');a.wait_for_selector('#gap')
 a.locator('nav button').nth(3).click();a.wait_for_selector('#useExperience');assert a.is_checked('#guardExperience');a.select_option('#criticVersion','v3');a.check('#useCEM');a.check('#stageGrip');a.check('#adaptiveGrip');assert a.is_checked('#useCritic');a.wait_for_function('document.querySelector("#criticInfo").innerText.includes("11266")');a.screenshot(path='adaptive/workbench.png')
 proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1600x1080','-r','25','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','16','-movflags','+faststart','adaptive/paired.mp4'],stdin=subprocess.PIPE)
 for arg in sys.argv[1:]:
  sid,num0=map(int,arg.split(","));idx=sid-1;panels=[]
  for arm,num in enumerate([num0]*4):
   a.click('#historyBtn');a.click(f'[data-demo="{arm+start}"]');a.wait_for_timeout(400);a.click(f'[data-i="{idx}"]')
   a.locator('#modalBody summary').last.click();a.click(f'[data-attempt="{num-1}"]');a.wait_for_function('document.querySelector("#scrub").max>1')
   s=arms[arm][idx]['attempts'][num-1];frames=json.load(gzip.open('runs/traces/'+s['trace']+'.gz'));shots=[]
   print(sid,arm,num,a.inner_text('#readout'))
   for t in range(0,1200,40):
    k=min(t//10,len(frames)-1)
    data=a.evaluate("""k=>{let e=document.querySelector('#scrub');e.value=k;e.dispatchEvent(new Event('input'));return document.querySelector('canvas').toDataURL().split(',')[1]}""",k)
    im=Image.open(io.BytesIO(base64.b64decode(data))).convert('RGBA');im.thumbnail((610,372));shots.append(im)
   panels.append((shots,s))
  for n in range(64):
   im=Image.new('RGB',(1600,1080),'#0c1521');d=ImageDraw.Draw(im)
   d.text((35,20),f'H54    /    第 {sid} 号石块    /    第 {num0} 次抓取',font=font(32),fill='white')
   d.text((1000,25),'1×    700 ms 撤托     '+(str(n*40)+' ms' if n<30 else '九项复验结果'),font=font(26),fill='#afc3dc')
   for i,(shots,s) in enumerate(panels):
    x=20+790*(i%2);y=78+500*(i//2);col=['#99bbff','#ffbb72','#c2adff','#65dfbf'][i]
    pic=shots[min(n,29)]
    d.rounded_rectangle((x,y,x+770,y+484),20,fill='#192839')
    im.paste(pic,(x+(770-pic.width)//2,y+38),pic)
    d.text((x+25,y+18),labels[i]+'   '+s['action'],font=font(23),fill=col)
    d.text((x+545,y+20),f"夹紧 ×{s['gain']:.2f}",font=font(25),fill=col)
    if n*40>s['stop']:
     if s['stable']:
      for j,label in enumerate(['持握','+50%','+100%','+X','−X','+Y','−Y','+扭','−扭']):
       x1=x+25+j*81
       d.rounded_rectangle((x1,y+377,x1+73,y+411),6,fill='#185548' if s['mask'][j]=='1' else '#ac4242')
       d.text((x1+36,y+394),label,font=font(18),fill='white',anchor='mm')
     d.text((x+24,y+435),s['reason']+('  '+str(s['mask'].count('1'))+'/9' if s['stable'] else ''),font=font(23),fill=col)
     d.text((x+357,y+436),'滑移 %.2f mm    穿透 %.3f mm'%(s['slip'],s['depth']),font=font(21),fill='white')
   proc.stdin.write(im.tobytes())
 proc.stdin.close();assert proc.wait()==0;assert not errors,errors
