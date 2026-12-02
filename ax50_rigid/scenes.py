"""Reuse scene object builders, without constructing any soft-hand solver."""
import importlib,json,sys
from pathlib import Path
import numpy as np
import warp as wp
from .runtime import HandRuntime
ROOT=Path(__file__).resolve().parents[1]

def _create_specialized(scene,object_xml=None,**kwargs):
    spec=json.loads((ROOT/'configs/newton_scenes.json').read_text())[scene]
    sys.path.insert(0,str(ROOT/spec['module_dir']))
    module=importlib.import_module(spec['module']);original=getattr(module,spec['class'])
    cls=type('Rigid'+original.__name__,(HandRuntime,),{'_add_brush':original._add_brush})
    hand=cls.__new__(cls)
    if scene in ('ax50-02','ax50-04','ax50-16'):
        task={'ax50-02':'fruit','ax50-04':'leaf','ax50-16':'latch'}[scene]
        hand.source_xml=module.SRC_XML;hand.clean_xml=module.CLEAN_XML
        module.OUT_DIR.mkdir(parents=True,exist_ok=True)
        hand.clean_summary=getattr(module,'clean_'+task+'_xml')(hand.source_xml,hand.clean_xml)
    if scene=='ax50-04':hand.extra_leaf_force=None
    if scene=='ax50-07':hand.object_xml=Path(object_xml) if object_xml is not None else module.OBJECT_XML
    if scene=='ax50-14':hand.brush_xml=module.DEFAULT_BRUSH_XML
    if scene=='ax50-05':
        kwargs.setdefault('position',module.MOUNT);kwargs.setdefault('orientation',module.HAND_ROT.as_quat())
    HandRuntime.__init__(hand,**kwargs)
    if scene=='ax50-02':
        hand.stem_state=wp.array(np.array([1.,module.STEM_L0,0.,0.,0.],np.float32),dtype=float,device=hand.device)
        hand.rigid_passive=lambda dt:wp.launch(module.stem_force_kernel,1,inputs=[hand.state.body_q,hand.state.body_f,hand.fruit_body,float(dt),hand.stem_state],device=hand.device)
        old_reset=hand.reset
        def reset():
            old_reset();hand.stem_state.assign(np.array([1.,module.STEM_L0,0.,0.,0.],np.float32))
        hand.reset=reset
    if scene=='ax50-04':
        hand.rigid_passive=lambda dt:wp.launch(module.leaf_passive,hand.leaf_dof_count,inputs=[hand.state.joint_q,hand.control.joint_f,hand.leaf_dof_idx],device=hand.device)
    return hand


def create(scene,object_xml=None,**kwargs):
    """One canonical hand API for all 22 object scenes; no legacy policy remapping."""
    scene=str(scene)
    if scene.isdigit():scene='ax50-'+scene.zfill(2)
    registry=json.loads((ROOT/'configs/newton_scenes.json').read_text())
    spec=registry[scene]
    if not scene.startswith('ax50-'):raise ValueError('Expected AX50 scene or numeric scene ID')
    kwargs.setdefault('wrist','six_axis')
    if scene!='ax50-05':kwargs.setdefault('position',(.25,.25,.35))
    if spec.get('adapter')=='generic':
        if object_xml is not None:raise ValueError('Generic scenes use their registered source asset')
        from .generic_scene import GenericScene
        hand=GenericScene(spec['source_scene'],**kwargs)
    else:hand=_create_specialized(scene,object_xml=object_xml,**kwargs)
    hand.scene_info=dict(id=scene,name=spec['name'],hand='AX50 RigidTactile 1.0.0',side=hand.side,wrist=hand.wrist,action_names=list(hand.action_names),physics='rigid_tactile',scope='scene integration; task controller and task success not certified',source_scene=scene[-2:])
    hand.object_body_indices=list(range(hand.hand_body_count,hand.model.body_count))
    shape_bodies=hand.model.shape_body.numpy()
    static_shapes=np.flatnonzero(shape_bodies<0)
    static_info=dict(shape_indices=static_shapes.tolist(),shape_names=[str(hand.model.shape_label[i]) for i in static_shapes],shape_pose_xyzw=hand.model.shape_transform.numpy()[static_shapes])
    original_observe=hand.observe
    def observe():
        result=original_observe();result['scene']=dict(hand.scene_info)
        result['objects']=dict(body_indices=hand.object_body_indices,body_names=[hand.body_names_all[i] for i in hand.object_body_indices],body_pose_xyzw=hand.state.body_q.numpy()[hand.object_body_indices],static=static_info)
        return result
    hand.observe=observe
    return hand
