#!/usr/bin/env python3
"""Compare retained continuous appearance with the rigid collision segments."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from ax50_rigid import HandRuntime
from ax50_visualskin import asset_path
import numpy as np,trimesh
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
fig=plt.figure(figsize=(12,9),facecolor='#202b34')
for column,side in enumerate(['left','right']):
 h=HandRuntime(side=side,device='cpu')
 visual=h.visual_skin();vertices,faces=visual.update(h.state.body_q)
 skin=dict(np.load(asset_path(side)/'display_skin.npz'))
 owner=skin['bone_indices'][np.arange(len(skin['vertices'])),np.argmax(skin['weights'],axis=1)]
 meshes=[(vertices,faces)]
 proxy_vertices=[];proxy_faces=[];offset=0
 for bone in np.unique(owner):
  name=str(skin['bone_names'][bone]);body=h.body_names.index(name)
  rest=skin['rest_body_q'][bone];pose=h.state.body_q.numpy()[body]
  local=Rotation.from_quat(rest[3:]).inv().apply(skin['vertices'][owner==bone]-rest[:3])
  hull=trimesh.convex.convex_hull(local)
  v=Rotation.from_quat(pose[3:]).apply(hull.vertices)+pose[:3]
  proxy_vertices.append(v);proxy_faces.append(hull.faces+offset);offset+=len(v)
 meshes.append((np.concatenate(proxy_vertices),np.concatenate(proxy_faces)))
 for row,(v,f) in enumerate(meshes):
  ax=fig.add_subplot(2,2,row*2+column+1,projection='3d',facecolor='#202b34')
  triangles=v[f][:,:,[0,2,1]]
  normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
  normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
  light=np.array([.3,-.4,.85]);shade=.35+.65*np.abs(normals@light)
  base=np.array([.28,.78,.69]) if row==0 else np.array([.85,.64,.30])
  colors=np.column_stack((shade[:,None]*base,np.ones(len(f))))
  ax.add_collection3d(Poly3DCollection(triangles,facecolors=colors,linewidths=0,antialiased=False))
  vv=v[:,[0,2,1]];center=(vv.min(axis=0)+vv.max(axis=0))/2;radius=np.ptp(vv,axis=0).max()*.52
  ax.set_xlim(center[0]-radius,center[0]+radius);ax.set_ylim(center[1]-radius,center[1]+radius);ax.set_zlim(center[2]-radius,center[2]+radius)
  ax.set_box_aspect((1,1,1));ax.view_init(elev=65,azim=-90);ax.set_axis_off()
  ax.set_title(side.title()+(' | continuous appearance' if row==0 else ' | 19 rigid skin segments'),color='white')
fig.suptitle('AX50 RigidTactile prototype | same joints and display skin | 0 soft particles',color='white',fontsize=15)
out=ROOT/'outputs/rigid_validation/appearance.png';out.parent.mkdir(parents=True,exist_ok=True)
fig.savefig(out,dpi=140,facecolor=fig.get_facecolor(),bbox_inches='tight');print(out)
