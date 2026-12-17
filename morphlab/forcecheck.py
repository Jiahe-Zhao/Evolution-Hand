from morphlab.forcep2 import *
def control(r):
 n,t,i=r['name'],r['task'],int(r['profile'])
 b=sim(n,t,i,True)
 assert all(np.isclose(float(r[key]),float(b[key]),atol=1e-8) for key in b if key not in ['name','task'])
 return sim(n,t,i,True,False,True)
if __name__=='__main__':
 rows=read(out/'pilot_valid.csv')+read(out/'extra_valid.csv')
 assert len(rows)==273
 with Pool(18) as pool:controls=pool.map(control,rows)
 write('frozen.csv',controls)
 write('validation.csv',rows)
 write('search.csv',read(out/'pilot_search.csv')+read(out/'extra_search.csv'))
 summary=[]
 for n in ['H00']+names:
  a=dict(name=n)
  for t in tasks:
   r=next(v for v in rows if v['name']==n and v['task']==t)
   f=next(v for v in controls if v['name']==n and v['task']==t)
   a[t]=int(r['passed']);a[t+'_fixed']=f['passed']
   for k in {'fragile':['peak_N','slip_mm','coverage'],'press':['rmse','band','mean_force'],'load':['slip_mm','angle_deg','peak_N']}[t]:a[t+'_'+k]=r[k]
  a['total']=sum(a[t] for t in tasks);summary.append(a)
 write('summary.csv',summary)
 for t in tasks:
  print(t,[(u,v,sum(a[t]==u and a[t+'_fixed']==v for a in summary[1:])) for u in range(2) for v in range(2)])
 print('all',sum(a['total']==3 for a in summary[1:]))
 with open(out/'contacts.csv','w') as f:
  w=csv.writer(f);w.writerow('hand task ms total_N thumb_N index_N tip_N load_N plate_mm slip_mm angle_deg peak_mm'.split())
  for n in pilot:
   for t in tasks:
    a=np.load(out/f'{n}_{t}.npy')
    for k,b in enumerate(a):
     w.writerow([n,t,k+1,b[32:51].sum(),b[48:51].sum(),b[33:36].sum(),b[35],b[54] if t=='load' else '',b[25]*1000 if t=='press' else '',b[52],b[53],b[51]])
