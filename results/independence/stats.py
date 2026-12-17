import csv,numpy as np
def read(f):return list(csv.DictReader(open(f+'.csv')))
def gather(f):return read('pilot_'+f)+read('extra_'+f)
def save(f,a):
 with open(f+'.csv','w') as h:
  w=csv.DictWriter(h,fieldnames=a[0]);w.writeheader();w.writerows(a)
V=gather('validation');E=gather('events');D=read('paired')
assert len(V)==273 and len(D)==728 and len(E)==91*23
def nameset(t):return {r['name'] for r in V if r['name']!='H00' and r['task']==t and r['passed']=='1'}
tasks=['single','async','isolate']
allpass=set.intersection(*(nameset(t) for t in tasks))
print('all',len(allpass),sorted(allpass))
for t in tasks:
 a=[r for r in V if r['task']==t and r['name']!='H00']
 print(t,len(nameset(t)),sum(int(r['events']) for r in a),[round(np.median([float(r[k]) for r in a]),3) for k in ['rms','idle_mm','lag_ms']],sum(float(r['pen'])>.8 for r in a))
for m,h in sorted({(r['move'],r['hold']) for r in D}):
 a=[r for r in D if r['name']!='H00' and r['move']==m and r['hold']==h];e=[r for r in E if r['name']!='H00' and r['move']==m and r['hold']==h]
 print(m,h,sum(int(r['passed']) for r in e),sum(float(r['idle_mm'])>3 for r in e),sum(float(r['extra_mm'])>3 for r in a),sum(int(r['direct_ms'])>0 for r in a))
print('control max',max(float(r['idle_only_mm']) for r in D))
for r in D:
 if r['name'] in ['H00','S072','S027','S095'] and r['hold']=='thumb':print(r)
a=[r for r in D if r['name']!='H00' and float(r['extra_mm'])>3];print(len(a),sum(int(r['direct_ms'])>0 for r in a))
save('validation',V);save('events',E);save('search',gather('search'))
