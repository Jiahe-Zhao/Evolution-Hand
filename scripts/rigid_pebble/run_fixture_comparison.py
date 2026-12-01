from fixture_control import *
data=extract();summary={}
for profile in ['base','elliptic10','elliptic100']:
 indent=.09;trials=[]
 for i in range(7):
  r=Fixture(data,'guided',profile,indent,gravity=False).run(.05)
  normal=(r['tail_left_N']+r['tail_right_N'])/2;trials.append(dict(indent_mm=indent,normal_N=normal))
  if abs(normal-.75)<=.015:break
  proposed=float(np.clip(indent*.75/max(normal,1e-9),.001,.7))
  if abs(proposed-indent)<1e-7:break
  indent=proposed
 print('CALIBRATION',profile,json.dumps(trials),flush=True)
 summary[profile]=dict(preload=trials,calibrated_each_jaw_N=normal,indent_mm=indent,runs={})
 for mode in ['guided','free']:
  tag=f'{profile}_{mode}';r=Fixture(data,mode,profile,indent).run(10.,tag);summary[profile]['runs'][mode]=r;print('RUN',tag,json.dumps(r),flush=True)
 if profile=='elliptic10':
  r=Fixture(data,'guided',profile,indent,dt=.000125,iterations=160).run(10.,'elliptic10_refined');summary[profile]['refined']=r;print('REFINED',json.dumps(r),flush=True)
 (FIX/'comparison_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
