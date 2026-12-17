from morphlab.p32 import *
from morphlab import p26support as b
def check():
 m,d,o=b.m,b.d,b.o
 a=[];h=[];r=b.sim(m,d,6,o,b.best,a,b.x[-1],h)
 assert r['ok']
 # Replay the free phase with fixed commands, instrument at the exact integration step.
 from morphlab.p32under import sim as replay
 z=Measure(m,6,o);A=[];q=replay(m,d,6,o,b.best,A,b.x[-1],None,z)
 assert np.array_equal(np.array(a),np.array(A))
 row=z.end(d,q['depth']);print(row)
 assert row['passed']
 rows=[dict(test='base',total_mJ=q['work_mJ'],**row)]
 for k in tests:rows.append(dict(test=k,**branch(m,d,6,o,k,q['depth'])))
 print([(r['test'],r['passed'],round(r['slip'],3)) for r in rows]);save('case',rows)
if __name__=='__main__':check()
