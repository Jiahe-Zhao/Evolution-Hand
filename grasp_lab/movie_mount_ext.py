"""Render paired first attempts at 1x with a contact force trace."""
from bench_mount_ext import *
from movie_mount import panel,ThreadingHTTPServer,Handler,Thread,sync_playwright,JS,Image,ImageDraw,font,subprocess
import math

def choose(keys):
    examples=[]
    for i in range(64):
        a,b=[read('test',k,i)['attempts'] for k in keys]
        if a and b:
            examples.append((i,a,b))
    chosen=[]
    for target in [(0,1),(1,0),(1,1),(0,0)]:
        pool=[(i,a,b) for i,a,b in examples if (a[-1]['all9'],b[-1]['all9'])==target]
        if pool:
            chosen.append(min(pool,key=lambda p:(sum(t[0]['all9']!=s for t,s in zip(p[1:],target)),p[0]))[0])
    return chosen

def paint(panels,i,n,size=None):
    im=Image.new('RGB',(1600,1030),'#0c1826')
    d=ImageDraw.Draw(im)
    white,dim='#f1f6fb','#aac0d4'
    def txt(x,y,t,size=23,col=white):
        d.text((x,y),t,font=font(size),fill=col,anchor='lm')
    prefix=f'H54  /  {size} mm' if size else 'H54'
    txt(35,50,f'{prefix}    /    新石块 {i+1:02d}    /    首抓同步对照',33)
    txt(1030,50,'1×     700 ms 撤托      '+(f'{n*40:4} ms' if n<30 else '结果停帧'),24,dim)
    ceiling=max(1,math.ceil(max(f[1] for p in panels for f in p[3])))
    for j,(key,t,shots,frames,final) in enumerate(panels):
        x=20+790*j
        col=['#ffbd76','#65e6c9'][j]
        mm,deg=GRID[key]
        d.rounded_rectangle((x,98,x+770,996),24,fill='#162538')
        txt(x+32,145,('原方案' if not j else '新候选')+f'      +{deg:g}°     /     向掌根 {mm} mm',29,col)
        im.paste(shots[min(n,len(shots)-1)].resize((545,392),Image.Resampling.LANCZOS),(x+4,186))
        txt(x+507,243,f'夹紧  ×{t["gain"]:.2f}',22,dim)
        if n*40>t['stop']:
            txt(x+507,309,t['reason'],23,'#68e4c0' if t['all9'] else '#ffbf80')
            txt(x+507,364,'抗扰   '+(str(t['mask'].count('1'))+' / 9' if t['stable'] else '未执行'),22)
            txt(x+507,419,'滑移   %.2f mm'%t['slip'],22)
            txt(x+507,474,'穿透   %.3f mm'%t['depth'],22)
        else:
            txt(x+507,312,'夹紧中' if n<18 else '已撤托',23,col)
            txt(x+507,375,'%.2f N'%frames[4*n][1],26)
        txt(x+32,612,'手对石块的接触法向力之和  /  N',22,dim)
        u=x+78
        for tick in (0,ceiling/2,ceiling):
            y=815-round(151*tick/ceiling)
            txt(x+18,y,f'{tick:g}',18,dim)
            d.line((u,y,u+640,y),fill='#32485e',width=1)
        for ms in (0,700,1200):
            px=u+round(640*ms/1200)
            txt(px-12,843,'撤托' if ms==700 else f'{ms} ms',18,dim)
            if ms==700:d.line((px,654,px,818),fill='#b4c9dc',width=2)
        points=[(u+round(640*f[0]/1200),815-round(151*f[1]/ceiling)) for f in frames[:4*n+1]]
        if len(points)>1:d.line(points,fill=col,width=3)
        d.line((x+30,884,x+740,884),fill='#344960',width=2)
        txt(x+32,936,'五次内九项全过',24,dim)
        if n>=30:txt(x+520,936,'通过' if final else '未通过',27,'#68e4c0' if final else '#ffbf80')
    return im

def main():
    keys=[REF,json.loads((OUT/'selection.json').read_text())['challenger']]
    cases=choose(keys)
    checks=[]
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    Thread(target=server.serve_forever,daemon=True).start()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',args=['--enable-unsafe-swiftshader'])
        page=browser.new_page()
        page.goto('http://127.0.0.1:%s/README.md'%server.server_port)
        page.evaluate(JS)
        proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1600x1030','-r','25','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','16','-movflags','+faststart',str(OUT/'paired.mp4')],stdin=subprocess.PIPE)
        for i in cases:
            panels=[panel(page,k,i,checks,'test',TEST,reader=read) for k in keys]
            print(i+1,[(p[1]['reason'],p[-1]) for p in panels],flush=True)
            for n in range(80):
                proc.stdin.write(paint(panels,i,n).tobytes())
        proc.stdin.close()
        assert proc.wait()==0
        browser.close()
    server.shutdown()
    (OUT/'clips.json').write_text(json.dumps(checks,indent=2)+'\n')
if __name__=='__main__':main()
