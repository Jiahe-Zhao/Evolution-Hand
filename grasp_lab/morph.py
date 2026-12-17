import xml.etree.ElementTree as ET
import numpy as np

def hand_xml(name,params):
    root=ET.parse('results/p41/'+name+'.xml').getroot()
    for body in root.iter('body'):
        key=body.get('name')
        if key.startswith('link_1_') and 'thumb' in params:
            length,radius=params['thumb'][:2]
            scale=np.array([radius,radius,length])/100
            if np.all(scale==1):continue
            mesh=root.find(f"./asset/mesh[@name='{key}']")
            mesh.set('scale',' '.join(map(str,scale)))
            inertia=body.find('inertial')
            for node in (body,inertia):
                node.set('pos',' '.join(map(str,np.fromstring(node.get('pos'),sep=' ')*scale)))
            ratio=np.prod(scale)
            inertia.set('mass',str(float(inertia.get('mass'))*ratio))
            I=np.fromstring(inertia.get('diaginertia'),sep=' ')
            Q=(I.sum()/2-I)*scale**2*ratio
            inertia.set('diaginertia',' '.join(map(str,Q.sum()-Q)))
            continue
        if key=='thumb_cmc_base':
            digit='thumb';part=0
        elif key.startswith('d'):
            digit,part=key.split('_');part=int(part)
        else:continue
        values=params.get(digit)
        if not values:continue
        length,radius,x,y,z=map(float,values)
        assert 70<=length<=130 and 70<=radius<=130 and max(abs(x),abs(y),abs(z))<=10
        pos=np.fromstring(body.get('pos'),sep=' ')
        if part==0:pos+=np.array([x,y,z])/1000
        else:pos[0]*=length/100
        body.set('pos',' '.join(map(str,pos)))
        if digit=='thumb':continue
        geom=body.find('geom')
        ends=np.fromstring(geom.get('fromto'),sep=' ')
        r=float(geom.get('size'));L=ends[3]
        volume=lambda a,b:b*b*(a+4*b/3)
        ends[3]*=length/100
        new=r*radius/100
        geom.set('mass',str(float(geom.get('mass'))*volume(ends[3],new)/volume(L,r)))
        geom.set('size',str(new));geom.set('fromto',' '.join(map(str,ends)))
    return root
