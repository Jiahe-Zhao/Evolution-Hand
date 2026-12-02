from common import *
sys.path.insert(0,str(ROOT/'scripts/nov20/ax50_pebble07'))
from render_pebble import VisualSkin,load_object,rot,camera,panel,strip,encode,setup_font,ImageDraw
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
p=argparse.ArgumentParser();p.add_argument('--lift-mm',type=float,default=10.);p.add_argument('--grip-target',type=float,default=.5);p.add_argument('--run-label',default='');p.add_argument('--side',choices=['left','right','both'],default='both');args=p.parse_args();args.mode='antipodal'
setup_font()
fig,axes=plt.subplots(5,1,figsize=(10,13),sharex=True)
for side in (['left','right'] if args.side=='both' else [args.side]):
 tag=side+'_'+args.mode+f'_{args.lift_mm:g}mm'
 if args.grip_target!=.5:tag+=f'_grip{args.grip_target:g}'
 if args.run_label:tag+='_'+args.run_label
 z=np.load(OUT/(tag+'.npz'));t=z['time'];bq=z['body_q'];names=list(map(str,z['body_names']));idx={n.rsplit('/',1)[-1]:i for i,n in enumerate(names)}
 rows=list(csv.DictReader((OUT/(tag+'.csv')).open()))
 vals=lambda key:np.array([float(r[key]) for r in rows])
 meta=json.loads((OUT/(tag+'_result.json')).read_text())
 plan_path=ASSETS/('antipodal_'+meta.get('plan_name','front_edge')+'_'+side+'.json');plan_meta=json.loads(plan_path.read_text());com_local=plan_meta.get('stone_com_body_m')
 skin=VisualSkin(side,names,device='cpu');geoms,fixed=load_object(ROOT/meta['object_xml'])
 points=[]
 for i in np.linspace(0,len(t)-1,12,dtype=int):
  v,f=skin.update(bq[i]);points.extend(v[::80])
 center=bq[0,idx['item'],:3];near=np.array([center+np.array([x,y,z]) for x in [-.028,.028] for y in [-.028,.028] for z in [-.018,.028]])
 dirs=[[-.65,-1,.48],[-.65,-1,.48] if args.run_label.startswith(('lower2','com','gentle')) else [1,.08,.16]]
 if side=='right':dirs=[np.array(d)*[1,-1,1] for d in dirs]
 cams=[camera(points,dirs[0]),camera(near,dirs[1])]
 contacts=json.loads((OUT/(tag+'_contacts.json')).read_text())
 frames=[]
 for i in np.unique(np.searchsorted(t,np.arange(t[0],t[-1],1/30)).clip(0,len(t)-1)):
  r=rot(bq[i,:,3:]);p=bq[i,:,:3];meshes=list(fixed)
  for g in geoms:
   j=idx[g['body']];meshes.append((g['v']@(r[j]@g['R']).T+p[j]+r[j]@g['p'],g['geom'][1],g['geom'][2],g['geom'][3]))
  v,f=skin.update(bq[i]);meshes.append((v,f,(222,174,143),'hand'))
  ims=[]
  for cam in cams:
   im=panel(meshes,cam);draw=ImageDraw.Draw(im)
   for c in contacts[i]:
    pt=np.asarray(c[:3])@cam[0]*cam[1]+cam[2];color=(255,80,50) if c[6]==0 else (40,210,255) if c[6]==1 else (180,180,180)
    draw.ellipse((pt[0]-3,pt[1]-3,pt[0]+3,pt[1]+3),fill=color)
    if c[6]<2:
     end=(np.asarray(c[:3])+.008*np.asarray(c[3:6]))@cam[0]*cam[1]+cam[2]
     draw.line((pt[0],pt[1],end[0],end[1]),fill=color,width=3)
     delta=end[:2]-pt[:2];length=np.linalg.norm(delta)
     if length>3:
      unit=delta/length;perp=np.array([-unit[1],unit[0]])
      draw.polygon([tuple(end[:2]),tuple(end[:2]-7*unit+3*perp),tuple(end[:2]-7*unit-3*perp)],fill=color)
   if com_local is not None:
    com=bq[i,idx['item'],:3]+r[idx['item']]@np.array(com_local);xy=com@cam[0]*cam[1]+cam[2];draw.ellipse((xy[0]-4,xy[1]-4,xy[0]+4,xy[1]+4),fill=(40,230,80));draw.text((xy[0]+6,xy[1]-12),'COM',fill=(20,160,50))
   ims.append(im)
  foot=[f't={t[i]:.2f}s | {rows[i]["phase"]}'+(f' | gap {float(rows[i]["bottom_clearance_mm"]):.2f}mm' if 'bottom_clearance_mm' in rows[i] else ''),f'Thumb {vals("thumb_N")[i]:.3f} N | Index {vals("index_N")[i]:.3f} N',f'Up {vals("hand_up_N")[i]:.3f} N | Hold {vals("stationary_held_s" if meta.get("stationary_hold_requested") else "held_s")[i]:.2f}s']
  frames.append(strip(ims,[side+' whole hand',side+' contacts / force on stone'],[foot,foot],f'AX50 | {side} | {args.run_label or args.mode} | 2x slow | best hold {(meta["max_stationary_hold_s"] if meta.get("stationary_hold_requested") else meta["max_unsupported_hold_s"]):.2f}s | '+('end supported' if float(rows[-1]['external_support_normal_N'])>=.02 else 'end unsupported')))
 frames[len(frames)//2].save(OUT/(tag+'_preview.png'));encode(OUT/(tag+'.mp4'),15,frames)
 axes[0].plot(t,vals('thumb_N'),label=side+' thumb');axes[0].plot(t,vals('index_N'),'--',label=side+' index')
 axes[1].plot(t,vals('hand_up_N'),label=side+' hand');axes[1].plot(t,vals('support_up_N'),'--',label=side+' support')
 axes[2].plot(t,vals('lift_mm'),label=side+' actual stone')
 axes[2].plot(t,vals('commanded_lift_mm'),'--',label=side+' command')
 axes[3].plot(t,vals('lateral_mm'),label=side+' lateral movement')
 axes[4].plot(t,vals('stationary_held_s' if meta.get('stationary_hold_requested') else 'held_s'),label=side+' continuous hold')
 if meta.get('wrist_freeze_time_s') is not None:
  for ax in axes:ax.axvline(meta['wrist_freeze_time_s'],ls='--',color='tab:blue' if side=='left' else 'tab:orange',alpha=.55)
 if meta['lift_gate_started_s'] is not None:
  for ax in axes:ax.axvline(meta['lift_gate_started_s'],ls=':',color='tab:blue' if side=='left' else 'tab:orange',alpha=.65)
for ax in axes:ax.legend();ax.grid(alpha=.25)
axes[0].set_ylabel('Finger normal force (N)');axes[1].set_ylabel('Vertical force (N)');axes[1].axhline(.4905,color='black',ls=':',label='weight');axes[2].set_ylabel('Stone rise (mm)');axes[3].set_ylabel('Lateral displacement (mm)');axes[4].set_xlabel('Physics time (s)');axes[4].set_ylabel('Continuous hold (s)');axes[0].axhline(max(.35,.7*args.grip_target),color='black',ls=':',label='grip gate')
fig.suptitle('Rigid hand pebble trial: '+args.mode)
for ax in axes:ax.legend()
fig.tight_layout();fig.savefig(OUT/('force_curves.png' if args.mode=='retarget' else args.mode+f'_{args.lift_mm:g}mm'+('_'+args.run_label if args.run_label else '')+'_force_curves.png'),dpi=160)
