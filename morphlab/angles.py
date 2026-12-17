from PIL import Image,ImageDraw
exec(open('morphlab/closefilm.py').read().split('for mode in')[0])
pic=Image.new('RGB',(1200,810))
b.qpos[:]=np.load(out/'handoff.npy')[150];mj.mj_forward(M,b)
for i,el in enumerate([-30,20,55]):
 for j,az in enumerate([0,55,110,160,220,285]):
  cam.azimuth=az;cam.elevation=el;cam.distance=.215;ren.update_scene(b,camera=cam)
  pic.paste(Image.fromarray(ren.render()).resize((200,150)),(200*j,160*i))
pic.crop((0,0,1200,480)).save(out/'angles.jpg');ren.close()
