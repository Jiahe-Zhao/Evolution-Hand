from morphlab.p33evo import *
def read(n):
 rows=list(csv.DictReader(open(root/(n+'.csv'))))
 for r in rows:
  for k in r:
   if k not in ['name','a','b']:r[k]=int(r[k]) if k in ['N','t','stable','valid','push','twist','all9','load'] else float(r[k])
 return rows
def entrants(a,num):
 # four distinct high-performance, high-coverage, economical and low-motion representatives
 picked=[]
 for k in ['all9','stable','work','slip'][:num]:
  left=[r for r in a if r not in picked]
  ranked=select(left);front=[r for r in ranked if r['rank']==1]
  good=[r for r in front if r['stable']>=max(z['stable'] for z in left)*.7]
  if k=='all9':who=max(front,key=lambda r:(r['all9'],r['stable'],-r['work']))
  elif k=='stable':who=max(front,key=lambda r:(r['stable'],r['all9'],-r['slip']))
  else:who=min(good,key=lambda r:(r[k],-r['all9'],-r['stable']))
  picked.append(next(r for r in a if r['name']==who['name']))
 return picked
def confirm():
 v=[]
 for t in [4,5,6]:
  for tag in ['I','G','R']:
   a=read('G1')+read('G2') if tag=='G' else read(tag)
   v+=entrants([r for r in a if r['t']==t],4)
 with Pool(22) as pool:
  vals=assess(pool,v,bank(pool,3303,12),'V');final=[]
  for t in [4,5,6]:
   for tag in ['I','G','R']:
    group=[r for r in vals if r['t']==t and r['name'].startswith(tag)]
    # lock robust representative first, select cost-efficient alternative at >=70% maximum stable count
    win=entrants(group,1)[0];final.append(win)
    if tag!='I':
     other=[r for r in group if r!=win]
     alt=min([r for r in other if r['stable']>=.7*max(a['stable'] for a in group)] or other,key=lambda r:(r['work'],-r['all9']))
     final.append(alt)
   final.append(dict(t=t,name='base'+str(t),a='',b='',**dict(zip(keys,[1,1,1,1,1,0,0,10]))))
  dump('lock',[{k:r[k] for k in ['t','name','a','b']+keys} for r in final])
  assess(pool,final,bank(pool,3304,32),'H')
if __name__=='__main__':confirm()
