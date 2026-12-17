"""Paired first-attempt replays from held-out stones, 1x, 25 Hz."""
from movie_topology import (ThreadingHTTPServer,Handler,Thread,sync_playwright,JS,
    Image,ImageDraw,font,io,base64,subprocess,geometry)
from bench_mount import GRID,OUT,CONTROL,TEST,read,lab,json
from server import frame

def label(k):
    x,a=GRID[k]
    return f'向掌根 {x:.2f} mm    绕 Z {a:+g}°' if x or a else '原版'
def choose(split):
    lock=json.loads((OUT/'selection.json').read_text())
    best=lock['joint']
    arms=[CONTROL[0],'p0'+best[2:],best[:2]+'a0',best]
    clips=[]
    for keys,name in [(CONTROL,'指定组合'),(arms,'搜索入选组合')]:
        rows=[[read(split,k,i)['attempts'] for k in keys] for i in range(64)]
        for sign in (1,-1):
            def contrast(i):
                ts=rows[i]
                def delta(x):return sign*(3*x[3]-sum(x[:3]))
                return (delta([b[0]['all9'] for b in ts]),
                        delta([b[-1]['all9'] for b in ts]),
                        delta([b[0]['stable'] for b in ts]),-i)
            i=max((i for i,b in enumerate(rows) if all(b) and i not in [c[1] for c in clips]),key=contrast)
            clips.append((name,i,keys))
    return clips

def panel(page,key,i,checks,split,seed,reader=read):
    row=reader(split,key,i)
    c=dict(lab.config('H54','E'),size=lab.V[key].size_mm)
    m,o,_,_=lab.build(key,i,seed)
    assert o['stone']==row['stone']
    q,_,remaining=lab.calibrate(m,o)
    assert not remaining
    o['pregrasp']=q.tolist()
    frames=[]
    gaps=[]
    palm,base=[int(m.body(b).geomadr[0]) for b in ('palm','link_1_0')]
    def record(t,d,force):
        gaps.append(1000*lab.mj.mj_geomDistance(m,d,palm,base,.1,None))
        if t%10==0:frames.append(frame(t,d,force))
    record.stride=1
    t=lab.attempts(dict(c,_hand='H54',tries=1),m,o,i,False,lambda k:(record,lambda:None))['attempts'][0]
    assert json.loads(lab.dump(t))==row['attempts'][0]
    checks.append(dict(case=i+1,key=key,first_gap_mm=gaps[0],min_gap_mm=min(gaps),steps=len(gaps)))
    parts=geometry(dict(c,sample=i,seed=seed))['parts']
    page.evaluate('p=>loadParts(p)',json.loads(lab.dump(parts)))
    shots=[Image.open(io.BytesIO(base64.b64decode(page.evaluate('p=>shot(p)',f[2])))).convert('RGB') for f in frames[::4]]
    return key,t,shots,frames,row['attempts'][-1]['all9']

def run(split="test",seed=TEST):
    scenes=choose(split)
    folder=OUT if split=="confirm" else OUT/"paired_check"
    folder.mkdir(exist_ok=True)
    checks=[]
    (folder/'clips.json').write_text(json.dumps(scenes,ensure_ascii=False,indent=2)+'\n')
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    Thread(target=server.serve_forever,daemon=True).start()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',args=['--enable-unsafe-swiftshader'])
        page=browser.new_page()
        page.goto('http://127.0.0.1:%s/README.md'%server.server_port)
        page.evaluate(JS)
        proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1600x1000','-r','25','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','16','-movflags','+faststart',str(folder/'paired.mp4')],stdin=subprocess.PIPE)
        for title,i,keys in scenes:
            print(title,i+1,keys,flush=True)
            panels=[panel(page,k,i,checks,split,seed) for k in keys]
            for n in range(80):
                im=Image.new('RGB',(1600,1000),'#0b1420')
                d=ImageDraw.Draw(im)
                def text(x,y,t,size=24,c='#e8f0fb'):
                    d.text((x,y),t,font=font(size),fill=c)
                text(34,23,f'H54    /    {title}    /    新石块 {i+1:02d} · 首抓',32)
                text(1030,28,'1×   700 ms 撤托     '+(f'{n*40} ms' if n<30 else '结果停帧'),24,'#abc1d6')
                for j,(k,t,shots,frames,final) in enumerate(panels):
                    x=18+791*(j%2)
                    y=82+454*(j//2)
                    col=['#9abeff','#63e7be'][j%2]
                    d.rounded_rectangle((x,y,x+772,y+437),18,fill='#162538')
                    im.paste(shots[min(n,len(shots)-1)],(x+4,y+53))
                    text(x+23,y+16,label(k),26,col)
                    text(x+501,y+74,'夹紧倍率  ×%.2f'%t['gain'],22,'#b9cde2')
                    if n*40<=t['stop']:
                        text(x+501,y+133,'接触   %.2f N'%frames[n*4][1],24)
                        text(x+501,y+191,'已撤托' if n>=18 else '夹紧中',22,col)
                    else:
                        text(x+501,y+119,t['reason'],23,'#64e2bd' if t['all9'] else '#ffbf86')
                        text(x+501,y+163,'首抓抗扰   '+(str(t['mask'].count('1'))+' / 9' if t['stable'] else '未执行'),22)
                        text(x+501,y+210,'滑移    %.2f mm'%t['slip'],21)
                        text(x+501,y+250,'穿透    %.3f mm'%t['depth'],21)
                        if t['stable']:
                            for a,v in enumerate(t['mask']):
                                d.rounded_rectangle((x+501+26*a,y+302,x+522+26*a,y+315),3,fill='#58d9b4' if v=='1' else '#ee766e')
                        text(x+501,y+358,'五次内   '+('通过' if final else '未过'),22,'#64e2bd' if final else '#ffbf86')
                proc.stdin.write(im.tobytes())
        proc.stdin.close()
        assert proc.wait()==0
        browser.close()
    server.shutdown()
    (folder/'assembly.json').write_text(json.dumps(checks,indent=2)+'\n')
if __name__=='__main__':run()
