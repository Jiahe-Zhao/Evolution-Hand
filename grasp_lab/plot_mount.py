"""Paired H54 rates. All search cells share the same colour scale."""
from movie_topology import Image,ImageDraw,font
from bench_mount import OUT,GRID,CONTROL,json
import csv

ink='#152d42'
muted='#526978'
amber='#d96319'
blue='#2263c8'
def plot(rows,lock):
    im=Image.new('RGB',(1830,1140),'#f5f8fa')
    d=ImageDraw.Draw(im)
    def txt(x,y,s,size=23,color=ink,anchor='lm'):
        d.text((x,y),str(s),font=font(size),fill=color,anchor=anchor)
    txt(52,62,'H54   /   拇指安装位置与朝向',43)
    txt(53,124,'同一批 32 块石头    ·    每格为成功率 %    ·    横轴为绕掌宽轴旋转角度    ·    纵轴为向掌根平移距离',25,muted)
    s={r['key']:r for r in rows if r['split']=='search'}
    def fill(p):
        a=(233,242,245)
        b=(6,100,102)
        return tuple(round(x+(y-x)*p) for x,y in zip(a,b))
    for panel,(metric,label) in enumerate([('first','首抓抓稳'),('strict','五次内九项抗扰全过')]):
        left=40+panel*900
        d.rounded_rectangle((left,178,left+850,890),25,fill='white')
        txt(left+32,229,label,33)
        txt(left+75,298,'mm',22,muted,'rm')
        for j in range(7):
            txt(left+151+104*j,298,f'{2.5*j:g}°',23,muted,'mm')
        for i in range(7):
            y=331+(6-i)*77
            txt(left+80,y+35,f'{i*5/3:.2f}'.rstrip('0').rstrip('.'),22,muted,'rm')
            for j in range(7):
                x=left+101+104*j
                k=f'p{i}a{j}'
                p=int(s[k][metric])/int(s[k]['n'])
                d.rounded_rectangle((x,y,x+98,y+70),8,fill=fill(p))
                if k=='p3a3' or k==lock['best']:
                    d.rounded_rectangle((x-1,y-1,x+99,y+71),8,outline=amber if k=='p3a3' else blue,width=5)
                txt(x+49,y+34,f'{p*100:.1f}',26,'white' if p>=.53 else ink,'mm')
    for idx,(k,color,name) in enumerate([('p3a3',amber,'指定叠加'),(lock['best'],blue,'搜索入选')]):
        mm,a=GRID[k]
        txt(60+900*idx,946,f'{name}     {mm:.2f} mm   /   {a:+g}°      抗扰 {s[k]["strict"]} / 32',26,color)
    txt(55,1010,'独立复验    /    64 块新石头    ·    五次内九项全过',26)
    held=[r for r in rows if r['split']!='search']
    for i,r in enumerate(held):
        x=54+(1720//len(held))*i
        k=r['key']
        mm,a=GRID[k]
        txt(x,1064,f'{mm:.2f} mm   {a:+g}°',21,muted)
        txt(x,1105,f'{100*int(r["strict"])/int(r["n"]):.1f}%',28,amber if k=='p3a3' else blue if k==lock['best'] else ink)
    im.save(OUT/('heatmap.png' if held[0]['split']=='confirm' else 'paired_check.png'))
if __name__=='__main__':
    plot(list(csv.DictReader(open(OUT/'summary.csv'))),json.loads((OUT/'selection.json').read_text()))
