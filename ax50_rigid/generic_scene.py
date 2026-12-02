"""AX50 object-scene adapter for the remaining legacy scene assets."""
import numpy as np
import warp as wp
from .runtime import HandRuntime
from .scene_assets import extract_objects

@wp.kernel
def object_springs(q:wp.array(dtype=float),qi:wp.array(dtype=int),di:wp.array(dtype=int),force:wp.array(dtype=float),stiffness:float,stop_stiffness:float,upper:float):
    i=wp.tid();x=q[qi[i]]
    force[di[i]]=-stiffness*x-stop_stiffness*(x-wp.clamp(x,0.,upper))

class GenericScene(HandRuntime):
    def __init__(self,scene,**kwargs):
        self.scene_id=scene;self.object_xml,self.asset_audit=extract_objects(scene)
        super().__init__(**kwargs)
        if scene in ('20','22'):
            wanted=['pull'] if scene=='20' else ['travel0','travel1']
            labels=[str(n).rsplit('/',1)[-1] for n in self.model.joint_label]
            rows=[labels.index(n) for n in wanted]
            self.spring_q=wp.array(self.model.joint_q_start.numpy()[rows],dtype=int,device=self.device)
            self.spring_d=wp.array(self.model.joint_qd_start.numpy()[rows],dtype=int,device=self.device)
            stiffness=130. if scene=='20' else 90.
            self.rigid_passive=lambda dt:wp.launch(object_springs,len(rows),inputs=[self.state.joint_q,self.spring_q,self.spring_d,self.control.joint_f,stiffness,0. if scene=='20' else 4000.,.006 if scene=='20' else .0038],device=self.device)
    def _add_brush(self,b):
        b.default_joint_cfg.target_ke=0.;b.default_joint_cfg.target_kd=0.
        from newton._src.sim.builder import _BuilderShapeCollisionFilterPairs
        if isinstance(b._shape_collision_filter_pairs,list):
            old=b._shape_collision_filter_pairs;b._shape_collision_filter_pairs=_BuilderShapeCollisionFilterPairs()
            for pair in old:b._shape_collision_filter_pairs.append(pair)
        b.add_mjcf(str(self.object_xml),collapse_fixed_joints=False)
        self.prop_body_count=b.body_count-self.hand_body_count
