from common import *
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
summary={};fig,ax=plt.subplots(3,1,figsize=(10,9),sharex=True)
for side in ['left','right']:
 tag=side+'_constrained_2.5mm';rows=list(csv.DictReader((OUT/(tag+'.csv')).open()));t=np.array([float(r['time_s']) for r in rows])
 get=lambda key:np.array([float(r[key]) for r in rows])
 pre=int(np.argmin(abs(t-1.2)));rep=json.loads((OUT/(tag+'_result.json')).read_text())
 summary[side]={'max_thumb_N':float(max(get('thumb_N'))),'max_index_N':float(max(get('index_N'))),'max_hand_up_N':float(max(get('hand_up_N'))),'prelift_max_finger_error_deg':float(get('max_finger_tracking_error_deg')[pre]),'sampled_max_self_contact_N':float(max(get('self_contact_peak_N'))),'bilateral_contact_fraction_over_1mN':float(np.mean((get('thumb_N')>.001)&(get('index_N')>.001))),'unsupported_hold_s':rep['max_unsupported_hold_s'],'all_finite':bool(np.isfinite(np.load(OUT/(tag+'.npz'))['joint_q']).all()),'weight_N':float(get('weight_N')[0])}
 ax[0].plot(t,get('thumb_N'),label=side+' thumb');ax[0].plot(t,get('index_N'),'--',label=side+' index')
 ax[1].plot(t,get('hand_up_N'),label=side+' hand');ax[2].plot(t,get('max_finger_tracking_error_deg'),label=side)
ax[0].set_ylabel('Stone contact normal (N)');ax[1].set_ylabel('Hand upward force (N)');ax[1].axhline(.4905,color='black',ls=':',label='stone weight');ax[2].set_ylabel('Max finger error (deg)');ax[2].set_xlabel('Physics time (s)')
for a in ax:a.legend();a.grid(alpha=.25);a.axvline(1.2,color='gray',ls=':')
fig.suptitle('Collision-aware pose search: contact restored, lift still unsuccessful');fig.tight_layout();fig.savefig(OUT/'diagnosis_comparison.png',dpi=150)
(OUT/'diagnosis_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))

