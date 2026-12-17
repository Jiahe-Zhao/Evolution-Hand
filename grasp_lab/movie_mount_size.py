"""Show the same rock at three scales, with an opposite example when available."""
from bench_mount_size import *
from movie_mount_ext import paint
from movie_mount import panel,ThreadingHTTPServer,Handler,Thread,sync_playwright,JS,subprocess

def choose():
    pool=[]
    for i in range(N):
        trials=[[read(s,k,i)['attempts'] for k in ARMS] for s in SIZES]
        if not all(all(pair) for pair in trials):continue
        diff=[b[-1]['all9']-a[-1]['all9'] for a,b in trials]
        first=[b[0]['all9']-a[0]['all9'] for a,b in trials]
        pool.append(((len(set(diff)),sum(map(abs,diff)),sum(x==y for x,y in zip(first,diff)),-i),i))
    return max(pool)[1]

def main():
    i=choose()
    checks=[]
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    Thread(target=server.serve_forever,daemon=True).start()
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='chrome',args=['--enable-unsafe-swiftshader'])
        page=browser.new_page()
        page.goto('http://127.0.0.1:%s/README.md'%server.server_port)
        page.evaluate(JS)
        proc=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1600x1030','-r','25','-i','-','-c:v','libx264','-pix_fmt','yuv420p','-crf','16','-movflags','+faststart',str(OUT/'paired.mp4')],stdin=subprocess.PIPE)
        for size in SIZES:
            def reader(s,k,index):return read(s,k.split('_')[1],index)
            panels=[]
            for k in ARMS:
                _,*data=panel(page,f'{size}_{k}',i,checks,size,SEED,reader)
                panels.append(('e2a0' if k=='m5' else 'e6a0',*data))
            print(size,i+1,[(p[1]['reason'],p[-1]) for p in panels],flush=True)
            for n in range(80):proc.stdin.write(paint(panels,i,n,size).tobytes())
        proc.stdin.close()
        assert proc.wait()==0
        browser.close()
    server.shutdown()
    (OUT/'clips.json').write_text(json.dumps(checks,indent=2)+'\n')
if __name__=='__main__':main()
