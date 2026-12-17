"""Visualise the same rest-space coefficients used by the viewer."""
import numpy as np
from PIL import Image
from base import unit,ramp
from exported import parse,joint_origins
from raster import raster,interp


def camera(v,transport,eyes):
    base=eyes.mean(0)
    span=float(np.linalg.norm(eyes[0]-eyes[1]))
    q=(v-base)/span
    ear=(q[:,0]>.82)&(q[:,2]<-.4)&(transport[:,0]>.075)
    if ear.sum()<8:return {}
    bounds=np.percentile(q[ear],[1.,99.],axis=0)
    center=bounds.mean(0)
    length=bounds[1,1]-bounds[0,1]
    if length<.45 or length>1.85:return {}
    # Use the same coordinates as the live view. Store metres relative
    # to the midpoint of the two eyes, before rig animation.
    views={'transmission':dict(offset=(span*center).round(7).tolist(),angle=57,
                                height=round(float(max(1.34,length*1.67)*span),7)),
            'curvature':dict(offset=(span*np.array([0,-.258,-.54])).round(7).tolist(),
                             angle=35,height=round(float(4.16*span),7))}
    if transport.shape[1]>=4:
        views['occlusion']=dict(offset=(span*np.array([0,-.795,.159])).round(7).tolist(),
                                angle=-15,height=round(float(1.41*span),7))
    return views


def plate(model,data):
    if not model.is_file():return {}
    surface=dict(parse(model,['Face'],transport=True)).get('Face')
    if not surface:return {}
    v,tri,n,values=surface
    eyes=np.array(list(joint_origins(model).values()))
    views=camera(v,values,eyes)
    size=1120
    base=eyes.mean(0)
    for name,lens in views.items():
        t=np.deg2rad(lens['angle'])
        co,si=np.cos(t),np.sin(t)
        R=np.array([[co,0.,-si],[0.,1.,0.],[si,0.,co]])
        view=(v-base-lens['offset'])@R.T
        px=size/lens['height']
        a,b,_=raster(view*[px,-px,1]+[size*.5,size*.5,0],tri,size)
        mask=a>=0
        field=interp(np.c_[values,n@R.T],tri,a[mask],b[mask])
        light=np.maximum(0.,unit(field[:,-3:])@unit(np.array([-.38,.46,1.])))
        if name=='transmission':
            alpha=ramp(.018,.54,field[:,0])**.54
            hue=np.array([67,91,99])+alpha[:,None]*[184,35,-52]
            hue+=ramp(.38,.72,field[:,0])[:,None]*[0,102,105]
        elif name=='occlusion':
            contact=np.clip(1.1*(field[:,2]-.52*field[:,3]),0.,.49)/.49
            hue=np.array([86,114,126])+contact[:,None]**.66*[158,8,-73]
        else:
            c=field[:,1]
            ridge=ramp(0.,.115,c)**.64
            valley=ramp(0.,.104,-c)**.64
            hue=np.array([113,136,142])+ridge[:,None]*[141,27,-46]+valley[:,None]*[-64,60,101]
        rgb=np.full((size,size,3),[26,36,41],np.uint8)
        rgb[mask]=np.clip(hue*(.55+.58*light[:,None]),0,255)
        data(name,Image.fromarray(rgb))
    return views

