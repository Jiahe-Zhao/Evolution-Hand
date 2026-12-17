"""Shared-scale paired H54 search heatmaps with untouched confirmation below."""
from bench_mount_ext import *
from movie_topology import Image,ImageDraw,font
import csv

def plot(rows,lock,path):
    im=Image.new('RGB',(1820,1240),'#f2f6fa')
    d=ImageDraw.Draw(im)
    ink,muted,orange,blue='#112e45','#496577','#da6310','#3152cb'
    def txt(x,y,s,size=23,c=ink,anchor='lm'):
        d.text((x,y),s,font=font(size),fill=c,anchor=anchor)
    txt(48,60,'H54    /    拇指安装扩展搜索',41)
    txt(50,121,'同一批 32 块石头    ·    每格为成功率 %    ·    横轴为绕掌宽轴旋转角度    ·    纵轴为向掌根移动距离',25,muted)
    def fill(p):
        return tuple(round(a+(b-a)*p) for a,b in zip((235,246,246),(0,78,83)))
    s={r['key']:r for r in rows if r['split']=='search'}
    for j,(metric,title) in enumerate([('first','首抓抓稳'),('strict','五次内九项抗扰全过')]):
        left=40+890*j
        d.rounded_rectangle((left,175,left+850,940),25,fill='white')
        txt(left+36,225,title,32)
        txt(left+75,296,'mm',22,muted,'rm')
        for y in range(7):
            txt(left+151+104*y,296,f'{15+y*2.5:g}°',23,muted,'mm')
        for x in range(8):
            v=330+(7-x)*74
            txt(left+76,v+32,str(3+x),24,muted,'rm')
            for y in range(7):
                u=left+102+104*y
                k=f'e{x}a{y}'
                p=int(s[k][metric])/int(s[k]['n'])
                border=orange if k==REF else blue if k==lock['challenger'] else None
                d.rounded_rectangle((u,v,u+98,v+68),9,fill=fill(p),outline=border,width=5)
                txt(u+49,v+33,f'{p*100:.1f}',25,'white' if p>=.48 else ink,'mm')
    for i,(k,col,tag) in enumerate([(REF,orange,'原方案'),(lock['challenger'],blue,'新候选')]):
        mm,a=GRID[k]
        txt(58+890*i,993,f'{tag}     +{a:g}°   /   {mm} mm      抗扰 {s[k]["strict"]} / 32',28,col)
    d.line((50,1043,1760,1043),fill='#b6cbd6',width=2)
    txt(55,1091,'独立复验    /    64 块新石头    ·    五次内九项全过',26)
    held=[r for r in rows if r['split']=='test']
    for i,r in enumerate(held):
        k=r['key']
        mm,a=GRID[k]
        u=54+i*430
        txt(u,1150,f'+{a:g}°    /    {mm} mm',23,muted)
        txt(u,1196,f'{100*int(r["strict"])/64:.1f}%   ({r["strict"]}/64)',30,
            orange if k==REF else blue if k==lock['challenger'] else ink)
    im.save(path)
if __name__=='__main__':
    plot(list(csv.DictReader(open(OUT/'summary.csv'))),json.loads((OUT/'selection.json').read_text()),OUT/'heatmap.png')
