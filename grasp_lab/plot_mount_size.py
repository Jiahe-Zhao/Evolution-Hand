"""Three matched object scales with paired uncertainty."""
from bench_mount_size import *
from movie_topology import Image,ImageDraw,font

def plot():
    rows={(int(r['split']),r['key']):r for r in csv.DictReader(open(OUT/'summary.csv'))}
    effects={r['size']:r for r in csv.DictReader(open(OUT/'effects.csv')) if r['metric']=='strict'}
    ink,dim='#172f43','#4c6579'
    colors=['#b45119','#007c78']
    im=Image.new('RGB',(1620,1000),'#f1f6f9')
    d=ImageDraw.Draw(im)
    def text(x,y,s,n=24,c=ink,a='lm'):
        d.text((x,y),s,font=font(n),fill=c,anchor=a)
    text(47,64,'H54    /    同一块石头，三档尺寸',42)
    text(48,126,'200 块新石头    ·    85 g    ·    拇指 +15°    ·    每块最多 5 次    ·    穿透上限 0.8 mm',24,dim)
    for j,k in enumerate(ARMS):
        text(1120+234*j,65,'●  向掌根 '+k[1]+' mm',25,colors[j])
    for j,(m,title) in enumerate([('first','首抓抓稳'),('first9','首抓九项全过'),('strict','五次内九项全过')]):
        x=36+520*j
        d.rounded_rectangle((x,183,x+502,679),20,fill='white')
        text(x+28,230,title,30)
        for value in range(0,101,20):
            y=600-3*value
            d.line((x+87,y,x+478,y),fill='#d0dfe7',width=2)
            text(x+75,y,str(value)+'%',18,dim,'rm')
        for i,size in enumerate(SIZES):
            u=x+153+128*i
            text(u,638,str(size)+' mm',21,dim,'mm')
            for b,k in enumerate(ARMS):
                p=int(rows[size,k][m])/N*100
                cx=u-31+62*b
                y=600-3*p
                d.rectangle((cx-24,y,cx+24,600),fill=colors[b])
                text(cx,y-18,f'{p:.1f}',21,colors[b],'mm')
    text(46,740,'五次内通过率差    /    9 mm 减 5 mm，单位为百分点',29)
    text(1145,740,'括号内为配对 95% 区间',23,dim)
    for i,s in enumerate(['40','50','60','overall']):
        x=46+i*394
        r=effects[s]
        text(x,816,s+' mm' if i<3 else '三档等权平均',24,dim)
        text(x,881,f"{float(r['pp']):+.1f}   ({float(r['low']):+.1f}, {float(r['high']):+.1f})",28)
    text(46,956,'三档共用相同的 200 个物体，按物体整体重采样。',22,dim)
    im.save(OUT/'comparison.png')
if __name__=='__main__':plot()
