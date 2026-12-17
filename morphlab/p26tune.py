from morphlab.p26review import *
rng=np.random.default_rng(342)
def sample2():
 x=copy.deepcopy(a[int(rng.choice([5,5,7,11,22]))][1])
 x[0]=np.clip(np.array(x[0])+rng.normal(size=5)*[.034,.036,.06,.07,.05],*m.jnt_range[20:25].T).tolist()
 x[1]=np.clip(a[5][1][1]+rng.normal(size=5)*.055,*m.jnt_range[25:30].T).tolist()
 x[2]=rng.uniform(.65,1.5);x[3]=rng.uniform(.05,.46);x[-1][2]=rng.uniform(.8,2.5);x[-1][4]=rng.uniform(.8,1.5)
 return x
if __name__=='__main__':
 xs=[sample2() for _ in range(2000)]
 with Pool(22) as pool:
  b=pool.map(review,xs,chunksize=4);c=[(v,x) for v,x in zip(b,xs) if v is not None]
  c.sort(key=lambda p:-(p[0][3]+p[0][4]+min(p[0][5]/30,4)-p[0][0]-p[0][1]/6))
  print(len(c));print(np.round([v for v,x in c[:6]],2));(out/'tune.json').write_text(json.dumps(c,default=float))
