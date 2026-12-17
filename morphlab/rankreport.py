import csv,collections
from pathlib import Path
def rank(path,src,N):
 d=collections.defaultdict(list)
 for r in csv.DictReader(open(path/src)):
  if r['mode']!='old':d[r['hand']].append(r)
 a=[]
 for n,rs in d.items():
  passed=[r for r in rs if int(r['pass'])]
  nums=[sum(int(r['finger'])==i for r in passed) for i in range(4)]
  assert len(rs)==168 and len({(r['mode'],r['trial'],r['finger']) for r in rs})==168
  a.append([n,sum(k>0 for k in nums),len(passed),min(nums),*nums,*[sum(r['mode']==s for r in passed) for s in ['ik',n+'_-0.22',n+'_0.22']]])
 assert len(a)==N
 a.sort(key=lambda r:(-r[1],-r[2],-r[3],r[0]))
 with open(path/'rank.csv','w') as f:
  w=csv.writer(f);w.writerow('name coverage passed weakest index middle ring little sync digit_late thumb_late'.split());w.writerows(a)
 b=[r for r in a if r[0]!='H00']
 print(path,collections.Counter(r[1] for r in b),[sum(r[i]>0 for r in b) for i in range(4,8)],[sum(r[i] for r in b) for i in [2,8,9,10]])
 for k,r in enumerate(a):
  if k<10 or r[0] in ['H00','S044','S124']:print(k+1,*r)
if __name__=='__main__':
 rank(Path('results/rank90'),'trials.csv',91)
 rank(Path('results/t6v3'),'contact.csv',10)
