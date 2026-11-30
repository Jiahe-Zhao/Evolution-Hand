"""Reuse scene object builders, without constructing any soft-hand solver."""
import importlib,json,sys
from pathlib import Path
import numpy as np
import warp as wp
from .runtime import HandRuntime
ROOT=Path(__file__).resolve().parents[1]

def create(scene,object_xml=None,**kwargs):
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
