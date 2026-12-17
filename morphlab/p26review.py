from morphlab.p26under import *
a=json.load(open(out/'seek.json'))
def review(x):
 c=control(*x[:4])
 if c is None:return
 H=[];r=sim(m,d,6,o,c,opt=x[-1],data=H);h=np.array(H)
 w=h[700:]
 if r['ok']:
  return [r['slip'],r['peak_N'],np.mean(h[650:700,6]),sum(h[650:700,6]>.05),sum(w[:,6]>.05),sum(w[:,14]>.01),np.mean(w[:,6]),w[-1,6],w[-1,1],np.mean(h[650:700,7]),sum(w[-100:,14]>.01)]
if __name__=='__main__':
 with Pool(20) as pool:
  b=pool.map(review,[x for r,x in a]);print(sorted([(i,np.round(y,3).tolist()) for i,y in enumerate(b) if y],key=lambda p:-(p[1][3]+p[1][4]+min(p[1][5]/10,8)))[:8])
