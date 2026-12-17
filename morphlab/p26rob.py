from morphlab.p26under import *
def examine(p):
 idx,x=p;c=control(*x[:4]);counts=[]
 for dx,dz in [(0,0),(-.85,-.85),(-.85,.85),(.85,-.85),(.85,.85),(0,.92),(.92,0),(-.92,0),(0,-.92)]:
  ob=copy.deepcopy(o);ob['pos'][0]+=dx/1000;ob['pos'][2]+=dz/1000
  r=sim(m,d,6,ob,c,opt=x[-1]);counts.append(int(r['ok']))
 return sum(counts),idx
if __name__=='__main__':
 s=json.load(open(out/'tune.json'))
 a=[(i,x) for i,(r,x) in enumerate(s) if r[3]>=49 and r[4]>=485 and r[2]>.65]
 print(len(a))
 with Pool(22) as pool:b=pool.map(examine,a)
 print(sorted(b,reverse=True)[:12]);(out/'ball_rob.json').write_text(json.dumps(b))
