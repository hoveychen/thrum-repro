"""Sample visible growth on the actual face in physical units.

Each surface candidate makes one decision across the calibrated views.
This prevents doubled density at a view boundary and sparse roots where
a frontal pixel covers several millimetres around the side of the jaw.
"""
import cv2
import numpy as np
from base import unit,ramp
from beard_signal import PITCH,texture
from hair_orientation import line
from raster import read,sample,raster,interp


def candidates(p,tri,rng,density):
    """Deterministic, area-proportional samples with uniform barycentrics."""
    a,b,c=p[tri].transpose(1,0,2)
    cross=np.cross(b-a,c-a)
    area=.5*np.linalg.norm(cross,axis=1)
    count=np.floor(density*area+rng.random(len(area))).astype(int)
    ids=np.repeat(np.arange(len(tri)),count)
    bc=rng.random((len(ids),2))
    outside=bc.sum(1)>1
    bc[outside]=1.-bc[outside]
    return ids,bc,interp(p,tri,ids,bc),unit(cross[ids])


def projection(data,q,*,surface=False):
    """Colour and line field on one registered plate."""
    weight=sample(data['weight'].astype('f'),q)
    length=sample(data['length'],q) if 'length' in data else np.ones(len(q))
    if surface:return weight,length,sample(data['rgb'],q).astype('f'),None
    image=data['rgb'].astype('f')
    base=cv2.GaussianBlur(image,(0,0),3.2)
    centre=sample(base,q)
    residual=sample(image,q)-centre
    silver=sample(data['silver'],q) if 'silver' in data else np.zeros(len(q))
    # Sparse stubble retains neutral local highlights. Dense regions need
    # a diffuse core. Preserve the actual light ends on a salt-and-pepper jaw.
    pigment=centre*(1.-(.10+.20*length)*(1.-silver))[:,None]+.89*residual
    return weight,length,np.clip(pigment,6.,245.),sample(data['flow'],q)


def profile(fit,side,ear_front):
    """Work at the same physical pitch in both side cameras, +u anterior.

    The first sculpt has no registered scan. Use its own lateral material
    as a weaker observation. Once a fit is available the scan is aligned
    by the same normal flow and forward/backward check as the skin bake.
    """
    from register import side_projections
    from cameras import project
    from skincam import prep,Camera
    from transfer_skin import tone
    from capture_set import digest
    key='west' if side>0 else 'east'
    path=fit.d/'scan'
    scan=fit.identity and all((path/f'{key}{k}.png').is_file() for k in ('','-normal'))
    # The frontal eye plane is the zero of the profile abscissa.
    o=np.array([126.,9.])
    y,x=np.indices((660,746),dtype='f')
    z=x/PITCH-o[0]
    h=y/PITCH-o[1]
    normalised=np.stack([np.zeros_like(z),-h,z],2)
    world=normalised*.01+[0.,fit.eye_y,fit.eye_z]
    if scan:
        cam=Camera(fit,key,prep(fit),'scan',tone(fit))
        if np.dot(cam.dir,[side,0.,0.])<.999:raise ValueError('Uncalibrated profile direction')
        xy=project(world,cam.cam)[:,:,:2].astype('f')
        src=xy+sample(cam.flow,xy)
        photo=sample(read(path/(key+'.png')),src)
        valid=sample(cam.margin,src)>6.
        support=sample(cam.support,xy)*ramp(6.,21.,sample(cam.margin,src))
        sources=['scan/'+key+k+'.png' for k in ('','-normal')]
    else:
        raw=side_projections(fit)[int(side<0)]
        xy=world[:,:,[2,1]]*[702,-702]+[580,820+fit.eye_y*702]
        photo=sample(raw,xy)
        valid=photo.max(2)>0
        support=.69*ramp(1.,4.,cv2.distanceTransform(valid.astype('B'),cv2.DIST_L2,5))
        sources=['target.glb']
    # Use the measured ear station and oral landmarks to isolate the
    # temporal cheek. The lobe and back of the neck cannot seed growth.
    jaw=(fit.eye_y-fit.v[747,1])*100.
    nose=(fit.eye_y-fit.v[317,1])*100.
    cheek=(h>.16*nose)&(h<.57*nose)&(z>-39.)&(z<-6.)
    bare=valid&cheek
    if bare.sum()<10*PITCH**2:return
    ref=float(np.median(cv2.cvtColor(photo,cv2.COLOR_RGB2GRAY)[bare]))
    upper=nose*ramp(ear_front+7.,-17.,z)
    safe=valid&(z>ear_front-9.)&(h>np.maximum(5.,upper))&(h<jaw+5.)&(z<6.)
    data=texture(photo,safe,bare,ref)
    data.update(rgb=photo,origin=o,support=support,inputs={k:digest(fit.d/k) for k in sources})
    return data

def length_support(data,region):
    """Upper quartile of the frontal evidence in one anatomical zone.

    A second view can reveal more roots but denser sampling does not
    demonstrate longer shafts. Weight by actual support, so a single
    strong highlight or a few fringe pixels cannot set the whole jaw.
    """
    selected=region&(data['weight']>0.)
    if not selected.any():return 0.
    length=data['length'][selected]
    weights=data['weight'][selected]
    order=np.argsort(length)
    total=np.cumsum(weights[order],dtype=float)
    return float(length[order[np.searchsorted(total,total[-1]*.75)]])


def underside(fit,data,p,tri):
    """Measure under the chin from the scan, never by stretching a front pixel.

    Sample at the photo detector's pitch in the XZ plane, on the fitted
    cheek and chin mesh. Only direct, well aligned hits carry evidence.
    A secondary view cannot turn sparse chin stubble into a long beard.
    """
    from projector import tripo,Surface
    from capture_set import digest
    from base import normals
    growth=data['weight']*data['zones']['chin']
    if not growth.any():return
    # The first sculpt may predate the material job. Do not mix the two.
    key='retexture' if fit.identity and (fit.d/'retexture.glb').is_file() else 'target'
    path=fit.d/(key+'.glb')
    if not path.is_file():return
    origin=np.array([80.,40.])
    grid=(p[:,[0,2]]*[1.,-1.]+origin)*PITCH
    hit,b,depth=raster(np.c_[grid,-p[:,1]],tri,720,640)
    level=100.*(fit.eye_y-fit.v[474,1])
    ok=(hit>=0)&(depth>level)
    if not ok.any():return
    xyz=interp(p,tri,hit[ok],b[ok])
    n=unit(interp(normals(p,tri),tri,hit[ok],b[ok]))
    vertices,uv,faces,pixels=tripo(fit,key)
    world=xyz*.01+[0.,fit.eye_y,fit.eye_z]
    with Surface(vertices,faces) as source:
        ix,ray=source.rays(world,n)
    success=ix>=0
    support=np.zeros_like(depth)
    support[ok]=success*ramp(.05,.43,ray[:,3])*ramp(.19,.077,abs(ray[:,2]))
    texel=interp(uv,faces,ix[success],ray[success,:2])*pixels.shape[:2][::-1]-.5
    if not len(texel):return
    rgb=np.zeros((*ok.shape,3),'B')
    seen=ok.copy()
    seen[ok]=success
    rgb[seen]=sample(pixels,texel)
    good=support>.2
    # The chart stops where the neck joins. There may be no bare skin,
    # so retain the noise floor measured on the subject's own cheeks.
    # Do not mistake an isolated ray miss for a black filament, or erode
    # the whole surrounding patch. The per-point support below still
    # rejects missed rays when deciding where a hair can actually grow.
    from bake import pull
    if not good.any():return
    rgb=pull(rgb,good)
    window=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    outline=cv2.morphologyEx(good.astype('B'),cv2.MORPH_CLOSE,window)
    distance=cv2.distanceTransform(outline,cv2.DIST_L2,5)
    field=texture(rgb,distance>PITCH,np.zeros_like(ok),data['exposure'],floor=data['report']['noise'])
    if not field['components']:return
    field.update(rgb=rgb,origin=origin,support=support,depth=depth,
                 inputs={path.name:digest(path)})
    return field


def tangent(flow,gravity,n,horizontal,vertical=1):
    """Lift the better resolved projected axis to the local tangent."""
    axis=line(flow)
    axis*=np.where((axis*gravity).sum(1)>0,1.,-1.)[:,None]
    strength=ramp(.1,.45,np.linalg.norm(flow,axis=1))[:,None]
    desired=unit(gravity*(1.-.78*strength)+axis*.78*strength)
    # Construct via the cross-product of two planes. No division at grazing angles.
    screen=np.column_stack([desired[:,1],desired[:,0]])
    plane=np.zeros_like(n)
    plane[:,horizontal]=screen[:,0]
    plane[:,vertical]=screen[:,1]
    along=unit(np.cross(n,plane))
    agreement=along[:,horizontal]*desired[:,0]-along[:,vertical]*desired[:,1]
    return along*np.where(agreement<0.,-1.,1.)[:,None]


class Growth:
    """A single set of observed regions for both the skin and the fibres."""
    def __init__(self,data,pos,tri,pixels,fit=None,*,mesh_path=None,texcoords=None):
        self.data,self.tri,self.fit=data,tri,fit
        self.grid=(pixels-data['origin'])@np.linalg.inv(data['axes'])
        origin=[0.,fit.eye_y,fit.eye_z] if fit is not None else np.zeros(3)
        p=self.p=(pos-origin)*(100. if fit is not None else 1./PITCH)
        self.depth=raster(np.c_[self.grid,p[:,2]],tri,*data['weight'].shape[::-1])[2]
        self.views={}
        if fit is None:return
        from hair_anatomy import Ears
        ears=self.ears=Ears(mesh_path,p,tri,texcoords=texcoords)
        self.lip=(fit.eye_y-fit.v[474,1])*100.
        self.jaw=(fit.eye_y-fit.v[747,1])*100.
        # The unrefined UV bake and the exported face share the same cameras.
        # Depth, triangle indices and ear distances must use each actual mesh.
        if not hasattr(fit,'growth_views'):
            views={}
            for side in (-1,1):
                area=data['report']['supportMm2']['right' if side>0 else 'left']
                if area<=0:continue
                plate=profile(fit,side,ears.front[int(side>0)])
                if plate is not None:views[side]=plate
            plate=underside(fit,data,p,tri)
            if plate is not None:views[2]=plate
            fit.growth_views=views
        for side,plate in fit.growth_views.items():
            data['report'].setdefault('inputs',{}).update(plate['inputs'])
            vertical=side==2
            region=data['zones'][{2:'chin',1:'right',-1:'left'}[side]]
            cap=length_support(data,region)
            plate={**plate,'length':np.minimum(plate['length'],cap)}
            key={2:'below',1:'west',-1:'east'}[side]
            data['report'].setdefault('lengthSupport',{})[key]=round(cap,5)
            coords=p[:,[0,2] if vertical else [2,1]]*[1.,-1.]
            depth=-p[:,1] if vertical else side*p[:,0]
            xy=(coords+plate['origin'])*PITCH
            d=raster(np.c_[xy,depth],tri,*plate['weight'].shape[::-1])[2]
            self.views[side]=plate,d

    def region(self,xyz):
        if self.fit is None:return np.ones(len(xyz),bool)
        return (-xyz[:,1]>0)&(-xyz[:,1]<self.jaw+6.)&(xyz[:,2]>-2.*self.fit.cfg.get('pupilSpanMm',62.5))

    def observe(self,ids,bc,xyz,n,*,surface=False):
        data,tri,fit=self.data,self.tri,self.fit
        q=interp(self.grid,tri,ids,bc)
        dz=sample(self.depth,q)-xyz[:,2]
        inside=((q>1)&(q<np.array(self.depth.shape[::-1])-2)).all(1)
        visibility=ramp(.19,.57,n[:,2])*ramp(1.7,.22,abs(dz))*inside
        margin=sample(np.asarray(data['margin'],'f'),q)
        coverage,length,rgb,flow=projection(data,q,surface=surface)
        upper=sample(data['moustache'].astype('B'),q,cv2.INTER_NEAREST)>0
        along=None
        if not surface:
            middle=data['q'][13,0] if 'q' in data else .5*self.depth.shape[1]
            sign=np.sign(q[:,0]-middle)
            gravity=unit(np.column_stack([np.where(upper,sign*1.35,-sign*.18),np.ones(len(q))]))
            vector=line(flow)@unit(data['axes'])
            physical=np.stack([vector[:,0]**2-vector[:,1]**2,2.*vector[:,0]*vector[:,1]],1)
            along=tangent(physical*np.linalg.norm(flow,axis=1)[:,None],gravity,n,0)
        coverage*=visibility
        best=coverage*n[:,2]
        camera=np.zeros(len(q),int)
        ear_clear=np.full(len(q),150.)
        if fit is not None:
            ear_clear=interp(self.ears.distance[:,None],tri,ids,bc)[:,0]
            x,y,z=xyz.T
            h=-y
            mouth=fit.v[474,0]*100.
            # Use each side's own oral corner. The midline of the mouth
            # need not coincide with the midpoint between the pupils.
            from conform import mirror
            lo,hi=np.sort(fit.v[[7192,mirror()[7192]],0])*100.
            span=np.maximum(1.,np.where(x>mouth,hi-mouth,mouth-lo))
            lateral=ramp(.93*span,1.47*span,abs(x-mouth))
            for side,(plate,depth) in self.views.items():
                if side==2:
                    coords=np.c_[x,-z]
                    angle=-n[:,1]
                    distance=h
                    visible=ramp(self.lip,self.jaw,h)
                    visible*=ramp(-6.,3.,z-self.ears.at(x)[0])
                else:
                    coords=np.c_[z,h]
                    angle=side*n[:,0]
                    distance=side*x
                    visible=lateral*(distance>0)*ramp(-9.,0.,z-self.ears.front[int(side>0)])
                uv=(coords+plate['origin'])*PITCH
                in_view=((uv>1)&(uv<np.array(depth.shape[::-1])-2)).all(1)
                dz=abs(sample(depth,uv)-distance)
                visible*=in_view*ramp(.18,.63,angle)*ramp(1.7,.22,dz)*sample(plate['support'],uv)
                if not visible.any():continue
                strength,extent,colour,vectors=projection(plate,uv,surface=surface)
                evidence=visible*strength
                score=evidence*angle
                use=(evidence>.01)&(score>best)
                coverage=np.maximum(coverage,evidence)
                if not use.any():continue
                if not surface:
                    if side==2:
                        # Under the jaw gravity projects toward the throat.
                        down=unit(np.c_[-x[use]/self.jaw,np.ones(use.sum())])
                        along[use]=tangent(vectors[use],down,n[use],0,2)
                    else:
                        down=unit(np.c_[np.clip((self.lip-h[use])/(self.jaw*.54),-.61,.5),np.ones(use.sum())])
                        along[use]=tangent(vectors[use],down,n[use],2)
                best[use]=score[use]
                camera[use]=side
                length[use],rgb[use]=extent[use],colour[use]
            coverage*=ramp(1.8,5.4,ear_clear)*ramp(2.8,4.2,margin)
        return coverage,length,rgb,camera,along,upper,margin,ear_clear


def bind(data,pos,tri,pixels,seed=71627,*,fit=None,mesh_path=None):
    if not data['report']['active']:return np.empty((0,12),'<f4')
    growth=Growth(data,pos,tri,pixels,fit,mesh_path=mesh_path)
    rng=np.random.default_rng(seed)
    ids,bc,xyz,n=candidates(growth.p,tri,rng,PITCH**2*.14)
    region=growth.region(xyz)
    ids,bc,xyz,n=(a[region] for a in (ids,bc,xyz,n))
    if not len(ids):return np.empty((0,12),'<f4')
    coverage,length,rgb,camera,along,upper,margin,ear_clear=growth.observe(ids,bc,xyz,n)
    keep=(coverage>.035)&(rng.random(len(coverage))<coverage)&(margin>2.8)
    keep&=np.linalg.norm(along,axis=1)>.98
    ids,bc,xyz,n,along,upper,margin,ear_clear,length,rgb,camera=[
        a[keep] for a in (ids,bc,xyz,n,along,upper,margin,ear_clear,length,rgb,camera)]
    a,u,v=pos[tri[ids]].transpose(1,0,2)
    dx=unit(u-a)
    dy=np.cross(n,dx)
    m=len(ids)
    along=unit(along+np.cross(n,along)*rng.normal(0,.14,(m,1)))
    components=np.stack([(along*k).sum(1) for k in (dx,dy)],1)
    limit=np.minimum(margin-1.6,ear_clear-.8)
    span=rng.uniform(1.3,4.6,m)*(.22+.78*length)*np.where(upper,.72,1.)
    span=np.minimum(span,.61*limit)
    lift=rng.uniform(.22,.54,m)
    bend=rng.uniform(-.29,.29,m)
    width=rng.uniform(.065,.136,m)*(.68+.32*length)
    rows=np.c_[ids,bc,components,span,bend,lift,width,rgb].astype('<f4')
    if not np.isfinite(rows).all() or (rows[:,1:3]<-1e-5).any() or (rows[:,1:3].sum(1)>1.00001).any():
        raise ValueError('Invalid facial hair binding')
    data['report']['candidatesByView']={k:int((camera==s).sum()) for k,s in [('front',0),('west',1),('east',-1),('below',2)]}
    return rows
