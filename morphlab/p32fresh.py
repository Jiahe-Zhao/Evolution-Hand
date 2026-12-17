from morphlab.p32 import *
if __name__=='__main__':
 with Pool(22) as pool:
  O=pool.map(position,[sample(h,3201,i) for i in range(64) for h in shapes]);(root/'3201.json').write_text(json.dumps(O))
  rows=[r for a in pool.imap_unordered(run,[(t,o) for o in O for t in (4,5,6)]) for r in a]
  save('fresh',sorted(rows,key=lambda r:(r['t'],r['shape'],r['i'],r['test'])))
  print(Counter(r['test'] for r in rows if r['passed']))
