from morphlab.p0 import *
from env_multi9_gpu import SCENE_CONFIGS
from tempfile import TemporaryDirectory

def test():
    cfg=dict(SCENE_CONFIGS['pebble07'],key_bodies=['probe','probe2'])
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/'probe.xml'
        path.write_text('''<mujoco model="metrology"><worldbody>
        <body name="probe" pos="-.098 .012 .099"><joint name="plunger" type="slide" axis="0 0 1" damping="0"/><geom type="box" size=".006 .004 .003" mass=".05"/></body>
        <body name="probe2" pos="-.053 .005 .084"><joint name="plunger2" type="slide" axis="0 0 1" damping="0"/><geom type="box" size=".005 .004 .003" mass=".02"/></body>
        </worldbody></mujoco>''')
        cfg['xml']=str(path);SCENE_CONFIGS['metrology']=cfg
        e=MineralV3Multi5GPUEnv('metrology',num_envs=2,rand_xyz_m=0,rand_rot_rad=0,rand_finger_rad=0)
    set_g(e,G);m=e.solver.mj_model
    ids=[next(i for i in range(m.nbody) if m.body(i).name.endswith(n)) for n in ('link_2_3','link_1_2')]
    print('init',e.q_view[0],m.body_mass[-2:],m.dof_damping[-2:])
    for _ in range(50):wp.capture_launch(e.step_graph)
    print('end',e.q_view[0],flush=True)
    y=[];maxpen=0; pairs=set()
    for i in range(200):
        src,dst=(e.state,e.nxt) if i%2==0 else (e.nxt,e.state)
        e.solver.step(src,dst,e.control,None,e.sim_dt)
        net,err,tan=measure(e);y.append(-net[:,ids,2]);d=e.solver.mjw_data;n=int(d.nacon.numpy()[0]);c=d.contact;dist=c.dist.numpy()[:n];maxpen=max(maxpen,float(-dist.min()))
        for b in m.geom_bodyid[c.geom.numpy()[:n][dist<0]]:pairs.add(tuple(sorted(map(int,b))))
    y=np.array(y);ref=m.body_mass[-2:]*G
    print('force',y.mean(0),y.std(0)/ref,ref,maxpen,pairs)
    ok=bool(np.all(abs(y.mean(0)/ref-1)<.05) and np.all(y.std(0)/ref<.05) and maxpen<.0008 and pairs=={(ids[0],m.nbody-2),(ids[1],m.nbody-1)})
    path=Path('results/morphlab/finger.json');path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(dict(passed=ok,tip_ids=ids,pairs=sorted(pairs),max_pen_mm=maxpen*1000,ref_N=ref.tolist(),mean_N=y.mean(0).tolist(),cv=(y.std(0)/ref).tolist(),samples_N=y.tolist()),indent=1))
    return ok
if __name__=='__main__':raise SystemExit(0 if test() else 1)
