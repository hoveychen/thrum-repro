"""Camera registration and high-frequency light removal for full-head texture transfer."""
from views import *
from bake import pad,pull,blur
from scipy.ndimage import gaussian_filter1d

N=2048
def projection_cage(owner):
    """Return a detached neutral cage with the appropriate ear position.

    face_shapes stores its neutral offsets in owner.v. Only the earlier
    capture cage lacks those offsets. Reapplying them to the finished
    geometry makes a projection depend on the order of the bake passes.
    """
    ears=(owner.identity or {}).get('registration',{}).get('auricle',{})
    fitted=any(ears.get(key,{}).get('accepted') for key in ('west','east'))
    if owner.camera_cage is None or fitted:return owner.v.copy()
    cage=owner.camera_cage.copy()
    if hasattr(owner,'fitted_shapes'):cage+=owner.fitted_offset
    return cage


def prep(fit):
    if hasattr(fit,'projection_meshes'):return fit.projection_meshes
    from dataclasses import replace
    owner=fit
    fit=replace(owner,v=projection_cage(owner))
    if hasattr(owner,'fitted_shapes'):shapes=owner.fitted_shapes
    else:shapes=face_shapes(fit)
    j,w=skeleton(fit.v)
    face=head_mesh(fit,shapes,j)
    neck=neck_mesh(fit,j,w,0)
    join_skin(face,neck)
    owner.projection_meshes=(face,neck)
    return owner.projection_meshes

def silhouette(rgb,semantic=None):
    """Estimate a connected subject without testing for a particular skin hue.

    Masks come from the aligned capture. The camera background provides
    independent support and a fallback for shots without usable labels.
    """
    shape=rgb.shape[:2]
    h,w=shape
    if semantic is not None and semantic.shape[:2]!=shape:
        raise ValueError('Segmentation resolution differs from the calibrated camera')
    def region(mask):
        fill=np.zeros(shape,'B')
        contours=cv2.findContours(mask.astype('B'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        if contours:cv2.drawContours(fill,[max(contours,key=cv2.contourArea)],-1,1,-1)
        return fill
    r=max(1,min(h,w)//17)
    corners=np.stack([rgb[:r,:r],rgb[:r,-r:],rgb[-r:,:r],rgb[-r:,-r:]]).reshape(-1,3)
    bg=np.median(corners,0).astype('f')
    delta=np.max(np.abs(corners-bg),axis=1)
    threshold=np.clip(7.+2.7*np.percentile(delta,75),11.,46.)
    raw=np.max(np.abs(rgb.astype('f')-bg),axis=2)>threshold
    fallback=region(cv2.morphologyEx(raw.astype('B'),cv2.MORPH_CLOSE,np.ones((5,5),'B')))
    if semantic is not None:
        fg=region((semantic.max(2) if semantic.ndim==3 else semantic)>100)
        fraction=fg.mean()
        common=(fg&fallback).sum()/max(1,int((fg|fallback).sum()))
        if .025<fraction<.975 and (common>.69 or not .025<fallback.mean()<.975):
            # Reject the thin strip of studio background that a mask may
            # include at the border. Holes inside the skin are infilled.
            if common>.69:fg=region(fg&cv2.dilate(fallback,np.ones((5,5),'B')))
            return fg
    if .025<fallback.mean()<.975:return fallback
    raise ValueError('No reliable subject silhouette in this capture')


def channel(field,valid):
    x,y,z=field.transpose(2,0,1)
    light=np.clip(53+109*z-53*x+56*y,10,250)
    return np.where(valid,light,0).astype('uint8')

def consistency(forward,backward):
    """Measure round trip error and local distortion in the flow grid."""
    h,w=forward.shape[:2]
    v,u=np.mgrid[:h,:w].astype('f')
    xy=np.dstack((u,v))+forward
    error=np.linalg.norm(forward+sample(backward,xy),axis=2)
    a,b=np.gradient(forward,axis=0),np.gradient(forward,axis=1)
    det=(1.+b[:,:,0])*(1.+a[:,:,1])-b[:,:,1]*a[:,:,0]
    border=np.minimum.reduce((xy[:,:,0],w-1-xy[:,:,0],xy[:,:,1],h-1-xy[:,:,1]))
    support=ramp(11.,1.5,error)*ramp(.14,.61,det)*ramp(2.15,1.43,det)
    return error,det,support*ramp(0,6,border)


def get_flow(dst,dst_ok,src,src_ok):
    # Relight both normal fields by the same synthetic source. Forward
    # and reverse solves are independent, including their pyramid state.
    def small(a,ok):
        return cv2.resize(channel(a,ok),(768,768),interpolation=cv2.INTER_AREA)
    a=small(dst,dst_ok)
    b=small(src,src_ok)
    def solve(x,y):
        dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        dis.setFinestScale(0)
        dis.setGradientDescentIterations(25)
        dis.setVariationalRefinementIterations(6)
        raw=dis.calc(x,y,None)
        return blur(np.clip(raw,-95,95),24)
    fwd=solve(a,b)
    rev=solve(b,a)
    error,jac,quality=consistency(fwd,rev)
    valid=a!=0
    if not valid.any():raise ValueError('Source rig misses the calibrated camera')
    summary=dict(grid=768,cyclePx=np.percentile(error[valid],[50,95]).round(4).tolist(),
                 foldoverFraction=round(float((jac[valid]<=0).mean()),6),
                 reliableFraction=round(float((quality[valid]>.6).mean()),6))
    # A smooth scalp often has no trackable features. At ambiguous
    # locations trust the calibrated camera more than the flow estimate.
    # Limit the displacement to a smooth field, then recheck its actual
    # local orientation and agreement with the observed normal field.
    fallback=blur((1.-quality)*ramp(6.,48.,error),25)
    field=fwd*(1.-.82*fallback[:,:,None])
    v,u=np.mgrid[:768,:768].astype('f')
    uv=np.dstack((u,v))
    camera=cv2.resize(dst,(768,768),interpolation=cv2.INTER_AREA)
    capture=cv2.resize(src,(768,768),interpolation=cv2.INTER_AREA)
    def agreement(d):
        other=sample(capture,uv+d)
        return np.sum(unit(camera)*unit(other),axis=2)
    agreement0=agreement(0.)
    matched=agreement(field)
    # A valid camera ray with consistent normals still supplies useful
    # low-frequency colour at a reduced weight. Folded and occluded rays
    # never contribute, even where this is the only camera.
    error2,jac2,_=consistency(field,rev)
    prior=ramp(.57,.936,matched)*ramp(2.24,1.42,jac2)*ramp(.16,.59,jac2)
    quality=(.76*quality+.24*prior+.435*prior*(1.-quality))
    quality*=ramp(.06,.31,jac2)*ramp(2.63,2.13,jac2)
    quality=blur(quality.astype('f'),2.1)*np.float32(jac2>0)
    angle=lambda a:round(float(np.degrees(np.median(np.arccos(np.clip(a[valid],-1.,1.))))),3)
    summary.update(originalDeg=angle(agreement0),warpedDeg=angle(matched),
                   supportedFraction=round(float((quality[valid]>.3).mean()),6),
                   acceptedReversals=int(((jac2<=0)&(quality>0)&valid).sum()))
    flow=cv2.resize(field*(N/768),(N,N),interpolation=cv2.INTER_CUBIC)
    support=cv2.resize(quality.astype('f'),(N,N),interpolation=cv2.INTER_LINEAR)
    return flow,support,summary


def normalized(ref,normal,valid,tone,source):
    rgb=ref.astype('f')
    # Large-scale skin color expressed in the neutral reference's color space.
    # Bound correction to retain sun damage, stubble and facial vascularity.
    pixels=rgb[::8,::8][valid[::8,::8]>0]
    avg=np.percentile(pixels,57,axis=0)
    ratio=np.clip(tone/avg,.79,1.31)
    rgb*=ratio
    lum=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    guide=valid.astype('f')*ramp(52,119,lum).astype('f')
    broad=blur(lum*guide,101)/np.maximum(.006,blur(guide,101))
    center=np.median(lum[::5,::5][valid[::5,::5]>0])
    gain=np.clip((center/np.maximum(broad,1))**.48,.88,1.17)
    rgb*=gain[:,:,None]
    local=lum-blur(lum,7)
    rgb+=np.clip(local,-7,7)[:,:,None]*(.42 if source=='scan' else .23)
    return pull(rgb.clip(0,255).astype('B'),valid>0)

class Camera:
    def __init__(self,fit,key,meshes,source,tone):
        self.fit=fit
        self.key=key
        from capture_set import CAMERAS,MATERIAL
        from fit_capture import calibration
        self.deg,self.pitch=(CAMERAS if key in CAMERAS else MATERIAL)[key]
        self.cam=calibration(fit,key)
        r,origin,scale=self.cam
        self.dir=r[2]
        self.scale=scale
        path=fit.d/'scan'
        v=np.vstack([m.v for m in meshes])
        n=np.vstack([m.custom_n for m in meshes])
        tri=triangles(np.vstack([meshes[0].f,meshes[1].f+len(meshes[0].v)]))
        q,b,self.depth=raster(project(v,self.cam),tri,N)
        valid=q>=0
        nn=np.zeros((N,N,3),'f')
        nn[valid]=interp(n@r.T,tri,q[valid],b[valid])
        src=read(path/(key+'.png'))
        capture_mask=path/(key+'-mask.png')
        labels=read(capture_mask) if capture_mask.is_file() else None
        mask=silhouette(src,labels)
        if key=='face':
            p=read(fit.d/'front.png')
            field=read(fit.d/'normal.png')
            # Map the reference frontal camera to the calibrated scan camera.
            origin2=fit.center
            projected=project(np.array([[0,fit.eye_y,fit.eye_z]]),self.cam)[0,:2]
            s=scale/fit.scale
            M=np.c_[np.eye(2)*s,projected-origin2*s]
            field=cv2.warpAffine(field,M,(N,N),borderValue=(128,128,255))
        else:
            field=read(path/(key+'-normal.png'))
        field=field.astype('f')/127.5-1
        field[:,:,0]*=-1
        from field_basis import calibrated
        field=unit(calibrated(fit,'front' if key=='face' else key,field))
        if key in MATERIAL:
            # There are no reliable optical-flow anchors on a bare crown.
            # An unconstrained flow can turn individual roots into parallel
            # scratches or cut holes where its Jacobian reverses. Keep the
            # orthographic camera used for the generator's render guide.
            flow=np.zeros((N,N,2),'f')
            alignment=np.sum(field*unit(nn),axis=2)
            self.support=ramp(.23,.79,blur(alignment,24.))
            summary=dict(method='guide',acceptedReversals=0,
                         supportedFraction=round(float(np.mean(self.support[valid]>.3)),6),
                         originalDeg=round(float(np.median(np.rad2deg(np.arccos(
                           alignment[valid].clip(-1.,1.))))),3))
        else:
            flow,self.support,summary=get_flow(nn,valid,field,mask)
        self.strokes=None
        if key=='above' and source=='scan' and all((path/f).is_file() for f in
             ('target-above.jpg','clay-crown.jpg','crown.png','crown-normal.png')):
            # An independently conditioned pole photo is a safer source
            # than a raised camera repeating elongated pixels in its guide.
            from scalp import copied_strokes
            self.strokes=copied_strokes(read(path/'target-above.jpg'),src,scale*.01)
            summary['copiedStrokeArea']=round(float(np.mean(self.strokes[valid]>.52)),5)
        summary['coverage']=round(float(mask.mean()),5)
        (fit.cache/('registration-'+key+'.json')).write_text(json.dumps(summary,indent=2))
        from follicles import support
        self.fibres=support(fit)
        # Camera-space surface slopes give skin detail across the temples.
        residual=field-blur(field,10)
        if source!='scan':src=read(path/(source+'-'+key+'.jpg'))
        use=mask if source=='scan' else silhouette(src)
        self.color=normalized(src,field,use,tone,source)
        if source=='scan' and key in MATERIAL:
            # The entire overhead shot may be covered with dark follicles.
            # Normalising its median to cheek colour removes the very
            # pigment this camera was added to capture.
            self.color=pull(src,use>0)
        self.chromatic=None
        if source=='scan' and self.deg and labels is not None:
            from chromatic import native
            self.chromatic=native(src,labels,scale*.01)
        # Preserve signal at the native sampling pitch before optical flow,
        # colour normalisation and angular blending can suppress it. Bands
        # correspond to 0.21, 0.73 and 2.95 mm in each orthographic camera.
        px=scale/100.
        lum=cv2.cvtColor(src,cv2.COLOR_RGB2GRAY).astype('f')
        a=blur(lum,.21*px)
        b=blur(lum,.73*px)
        c=blur(lum,2.95*px)
        bands=np.stack([lum-a,a-b,b-c],-1)
        self.bands=(128.+2.35*bands).round().clip(0,255).astype('B')
        self.flow=flow
        self.margin=cv2.distanceTransform(use,cv2.DIST_L2,5)
        self.surface=(np.clip(residual,-.42,.42)*285+128).clip(0,255).astype('uint8')
        self.high=(np.clip(field,-1,1)*127+128).astype('uint8')
        frame=np.where(use[:,:,None]>0,self.color,248).astype("B")
        cv2.drawContours(frame,cv2.findContours(use,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],-1,(240,220,10),2)
        grid=project(meshes[0].v,self.cam).astype('f')
        vis=grid[:,2]>sample(self.depth,grid[:,:2])-.022
        disp=grid[:,:2]+sample(flow,grid[:,:2])
        cv2.polylines(frame,[disp[ix].astype('i') for ix in meshes[0].f[vis[meshes[0].f].all(1)]],True,(22,210,168),1,cv2.LINE_AA)
        save(fit.cache/('aligned-'+key+'.jpg'),frame)

    def evaluate(self,pts,n,*,chroma=False):
        uvz=project(pts,self.cam).astype('f')
        xy=uvz[:,:2]
        dirCos=(n*self.dir).sum(1).astype('f')
        in_frame=(xy.min(1)>1)&(xy.max(1)<N-2)
        # Visibility is tested against *both* materials together, so jaw,
        # earlobe, cheek and nose occlusions land on the correct surfaces.
        dz=sample(self.depth,xy)-uvz[:,2]
        srcxy=xy+sample(self.flow,xy)
        safe=ramp(1,24,sample(self.margin,srcxy))
        quality=sample(self.support,xy)
        confidence=in_frame*ramp(.002,.56,dirCos)*ramp(.045,.004,dz)*safe
        confidence*=quality
        weight=confidence*np.maximum(.04,dirCos)**5
        col=sample(self.color,srcxy)
        r=(sample(self.surface,srcxy).astype('f')-128)/285
        high=r@self.cam[0].astype('f')
        g=(sample(self.high,srcxy).astype('f')-128)/127
        delta=g@self.cam[0].astype('f')-n
        normal=high+np.clip(delta,-.34,.34)*.32
        # Give the pinna a single calibrated camera. Peripheral cameras
        # can otherwise paint its silhouette a second time on the temple.
        x,y,z=pts.T
        ear=ramp(.43,.58,abs(x))*ramp(.88,.665,z)*ramp(-.13,.14,z)
        ear*=ramp(.36,.125,y-self.fit.eye_y)*ramp(-.742,-.483,y-self.fit.eye_y)
        if abs(self.deg)==90:
            weight=weight*(1+4*ear)+.065*ear*safe*quality*ramp(.043,0,dz)*ramp(-.64,.15,dirCos)*(x*self.dir[0]>0)
        elif self.deg==180:
            weight*=1-.92*ear*ramp(-.18,.08,n[:,2])
        else:weight*=1-.99995*ear
        lower=ramp(.40,.605,self.fit.eye_y-y)*ramp(.19,.331,abs(x))*ramp(.87,1.241,z)
        if abs(self.deg)==47:
            weight*=1+(3.+5.5*self.fibres)*lower
        if self.deg==0:weight*=1-.88*lower
        if self.pitch:
            # The elevated capture is a second view of the scalp. Never
            # let its downward-looking eye and nose pixels reach the face.
            cap=ramp(.36,.72,y-self.fit.eye_y)*ramp(.18,.71,n[:,1])
            weight*=cap*(1.+3.*ramp(.53,.86,n[:,1]))
            if self.strokes is not None:
                # The competing overhead ray has a high incidence angle
                # only on the turning dome. Leave the low forehead alone.
                reliable=ramp(.46,.69,n[:,1])*ramp(.48,.72,y-self.fit.eye_y)
                weight*=1.-.999*sample(self.strokes,srcxy)*reliable
        # Sample only visible rays. Cubic interpolation maintains the
        # width of stubble without synthesising additional hairs.
        bands=np.zeros_like(col,dtype='f')
        use=weight>1.e-6
        if use.any():
            raw=sample(self.bands,srcxy[use],cv2.INTER_CUBIC)
            bands[use]=(raw.astype('f')-128.)/2.35
        result=weight.astype('f'),col,normal,bands
        if not chroma:return result
        ink=np.zeros_like(col,dtype='f')
        if self.chromatic is not None and use.any():
            ink[use]=sample(self.chromatic,srcxy[use])
        return *result,ink

if __name__=='__main__':
    for c in sys.argv[1:]:
        fit=conform(c);meshes=prep(fit)
        cam=Camera(fit,'west',meshes,'scan',np.array([180,134,115]))
        print('Flow magnitude (px)',c,np.percentile(np.linalg.norm(cam.flow,axis=2),[50,90,99]))
