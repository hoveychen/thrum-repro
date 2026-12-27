"""Bake the camera-space signals through a subdivided, UV-split tangent frame."""
from anatomy import *
from pigment import Pigment
from skin_relief import use_luminance
from PIL import Image

def blur(a,s):
    if s>8:
        h,w=a.shape[:2];step=int(s/5)
        return cv2.resize(cv2.GaussianBlur(cv2.resize(a,(w//step,h//step),interpolation=cv2.INTER_AREA),(0,0),s/step),(w,h),interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(a,(0,0),s)

def unshade(rgb,mask,center):
    # Estimate pigment independently of the broad key using paired locations on
    # either cheek. Preserve freckles, blush, dark eyebrows, creases and scars.
    rgb=rgb.astype('f')
    skin=(mask[:,:,0]>150)&(mask[:,:,1]<120)
    guide=skin.astype('f')
    lum=rgb@np.array([.3,.57,.13],'f')
    mid=np.median(lum[skin])
    guide*=ramp(.42,.88,lum/mid)
    def low(s):return blur(lum*guide,s)/np.maximum(.001,blur(guide,s))
    a=low(80)
    mirrored=a[:,np.clip(np.rint(center*2-np.arange(rgb.shape[1])).astype(int),0,rgb.shape[1]-1)]
    broad=.65*(np.maximum(1,mirrored)/np.maximum(a,1))**.45+.35
    gain=np.clip(broad*(mid/np.maximum(a*broad,1))**.64,.72,1.42)
    # Desaturating hot spots in the source become pigment again via local chroma.
    level=low(19)
    clip=.53*ramp(.99,1.42,lum/np.maximum(level,25))*guide
    corrected=rgb*(gain*(1-clip*.33))[:,:,None]
    return np.clip(corrected,0,255).astype('uint8')

def pull(img,valid):
    _,labels=cv2.distanceTransformWithLabels((~valid).astype('uint8'),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
    table=np.empty((labels.max()+1,)+img.shape[2:],img.dtype)
    table[labels[valid]]=img[valid]
    return table[labels]

def pad(a,mask):
    # Propagate island borders into empty texels before mip generation.
    if mask.all():return a
    return pull(a,mask)

def bake_head(fit,mesh,out,size=3072,roots=True):
    out.mkdir(exist_ok=True,parents=True)
    mask=read(fit.d/'mask.png')
    paint=Pigment(fit)
    capture=read(fit.d/'front.png')
    skin=mask.max(2)>100
    eye=(mask[:,:,2]>160)&(mask[:,:,0]<110)
    source=unshade(capture,mask,fit.center[0])
    source=pull(source,skin&~cv2.dilate(eye.astype('uint8'),np.ones((4,4),'uint8')).astype(bool))
    save(fit.cache/'diffuse.jpg',source)
    lum=cv2.cvtColor(source,cv2.COLOR_RGB2GRAY).astype('f')
    field=read(fit.d/'normal.png').astype('f')/127.5-1
    field[:,:,0]*=-1
    from field_basis import calibrated
    field=unit(calibrated(fit,'front',field))
    # Remove the directional lobe in the "flat-lit" capture. Fit low-order
    # diffuse irradiance robustly, rejecting brows, nostrils, lips and stubble.
    rgb=source.astype("f")
    px,py=fit.center
    keep=(mask[:,:,0]>150)&(mask[:,:,1]<100)&(field[:,:,2]>.18)
    keep[int(py+fit.scale*.43):]=False
    keep[:int(py-fit.scale*.67)]=False
    def basis(v):
        x,y,z=v.T
        return np.stack((x,y,z-1,x*y,x*z,y*z,x*x-y*y,np.ones_like(x)),1)
    iy,ix=np.where(keep)
    iy=iy[::16];ix=ix[::16]
    A=basis(field[iy,ix])
    observed=np.log(np.maximum(14,rgb[iy,ix]@np.array([.31,.56,.13])))
    wt=np.ones_like(observed)
    for it in range(5):
        h=np.linalg.lstsq(A*wt[:,None],observed*wt,rcond=None)[0]
        wt=np.minimum(1,.1/(1e-5+np.abs(observed-A@h)))
    h[-1]=0
    # Operate on smooth normals. Microrelief comes from the tangent map.
    delta=basis(blur(field,12).reshape(-1,3))@h.astype("f")
    gain=np.exp(np.clip(-.76*delta.reshape(keep.shape),-.22,.285))
    source=np.clip(rgb*gain[:,:,None],0,255).astype('uint8')
    save(fit.cache/'neutralized.jpg',source)
    residual=field-blur(field,8)
    fine=lum-blur(lum,2.4)
    if use_luminance(fit.cfg):
        dx=cv2.Sobel(fine,cv2.CV_32F,1,0,ksize=3)/8
        dy=cv2.Sobel(fine,cv2.CV_32F,0,1,ksize=3)/8
        residual[:,:,0]-=np.clip(dx,-12,12)*.009
        residual[:,:,1]+=np.clip(dy,-12,12)*.009
    target=read(fit.cache/'sculpt.png')
    back=read(fit.cache/'rear.png')
    zmap=np.load(fit.cache/'sculpt.npy')
    bmap=np.load(fit.cache/'rear.npy')
    def target_color(im,z):
        valid=(abs(z)<2)&(im.max(2)-im.min(2)>15)
        return pull(im,valid)
    target=target_color(target,zmap);back=target_color(back,bmap)
    # Neutralize Tripo colour cast against the de-lit cheeks.
    ids=[50,280,123,352,101,330,117,346,10,151,108,337]
    tone=np.median(sample(source,fit.pts[ids]),axis=0)
    ratio=np.clip(tone/np.median(sample(target,landmarks(fit.d,'sculpt')[ids]),axis=0),.7,1.35)
    dist=cv2.distanceTransform(skin.astype('uint8'),cv2.DIST_L2,5)
    pos,uv,n,t,hand,f,vi=mesh.frame()
    q,b,_=raster(np.c_[uv*[size,-size]+[-.5,size-.5],np.ones(len(uv))],f,size)
    valid=q>=0
    albedo=np.zeros((size,size,3),'uint8')
    normal=albedo.copy();orm=albedo.copy()
    for start in range(0,size,64):
        r=slice(start,start+64)
        ind=valid[r]; hit=q[r][ind];bar=b[r][ind]
        if not len(hit):continue
        posw=interp(pos,f,hit,bar).astype('f')
        nw=unit(interp(n,f,hit,bar)).astype('f')
        tangent=unit(interp(t,f,hit,bar)).astype('f')
        bitan=np.cross(nw,tangent)*hand[f[hit,0],None]
        pp=fit.pixels(posw).astype('f')
        ps=fit.project_target(posw).astype('f')
        X,Y,Z=posw.T
        x=abs(X);y=Y-fit.eye_y
        mid=sample(source,pp,cv2.INTER_CUBIC).astype('f')
        semantic=sample(mask,pp)
        lip=(semantic[:,1]>150)&(semantic[:,0]<130)
        brow=(semantic[:,1]>150)&(semantic[:,0]>130)
        tripo=sample(target,ps)*ratio
        rear=sample(back,ps)*ratio
        expected_z=(Z-fit.eye_z)*fit.ss/1860+fit.zs
        err=abs(expected_z-sample(zmap,ps))
        # Mix less saturated side and back projections at occlusions, including ears.
        w=ramp(fit.eye_z-1.10,fit.eye_z-.52,Z)*.5+.5*ramp(-.55,.18,nw[:,2])
        w*=ramp(-1.25,-.9,y)
        around=tripo*w[:,None]+rear*(1-w[:,None])
        around=around*.73+tone*.27
        around=around*(.82+.18*ramp(.92,.58,x))[:,None]
        front=ramp(.025,.61,nw[:,2])*ramp(fit.eye_z-1.0,fit.eye_z-.32,Z)
        front*=ramp(1,45,sample(dist,pp))*ramp(-1.25,-1.03,y)
        front=np.maximum(front,ramp(.58,.42,x)*ramp(fit.eye_z-.34,fit.eye_z-.15,Z)*ramp(-1.15,-.98,y))
        # Occlusions inside nostrils or oral cavity get no projected skin light.
        crease=np.clip((.7-nw[:,2])*.5,0,.7)*ramp(.38,.17,x)*ramp(fit.eye_z-.03,fit.eye_z+.1,Z)*ramp(-.08,-.28,y)
        daylight=paint.albedo(posw,nw,front,mid,around,tone,ratio,roots)
        under=np.exp(-((x-.30)/.24)**2-((y+.065)/.129)**2)
        glabellaShade=np.exp(-((x-.19)/.19)**2-((y-.042)/.13)**2)
        bleach=(.18*glabellaShade+.075*under)*(1-ramp(81,154,daylight[:,1]))
        if fit.identity:
            # Remove the reflected shadow below the lower rim, keeping
            # fine pores, the tear line and hairs as high-frequency signal.
            contact=ramp(.048,.105,-y)*ramp(.245,.148,-y)
            socket=(.185*under*contact+.092*glabellaShade)*front
            # Keep the darker tissue surrounding the lid, especially on the
            # lower fold. Apply compensation to broad cast shade only.
            bleach=.55*bleach+.41*socket*(1.-ramp(78,141,daylight[:,1]))
            bleach*=1.-.84*brow.astype('f')
            daylight+=(np.array([.96,.98,1.04])*tone-daylight)*(.032*front*under)[:,None]
        daylight+=bleach[:,None]*(tone-daylight)
        daylight*=1-.09*ramp(.28,.11,x[:,None])*ramp(.15,-.06,y[:,None])*ramp(168,222,daylight[:,1:2])
        albedo[r][ind]=np.clip(daylight*(1-.46*crease[:,None]),0,255)
        model=sample(field,pp)
        high=sample(residual,pp)
        diff=(model-nw)
        weight=ramp(.25,.87,(model*nw).sum(1))*front
        perturbed=unit(nw+np.clip(diff,-.58,.58)*(.61*weight[:,None])+np.clip(high,-.24,.24)*(.72*front[:,None]))
        nt=unit(np.stack([(perturbed*a).sum(1) for a in [tangent,bitan,nw]],-1))
        # Our native UV is Y-up. glTF material UV is Y-down. The writer also
        # negates TANGENT.w so the two signs cancel when reconstructing N.
        nt[:,1]*=-1
        normal[r][ind]=np.clip(nt*127.5+128,0,255)
        micro=sample(fine,pp)
        ao=1-.5*crease-.24*ramp(.008,.045,err)*ramp(.05,-.35,nw[:,2])
        rough=.575+.075*ramp(.27,.62,x)-.135*lip+.07*brow-.07*ramp(.24,.09,x)*ramp(-.62,-.52,y)+np.clip(-micro*.003,-.06,.07)
        if fit.identity:
            plane=np.exp(-((x-.297)/.31)**2-((y+.24)/.208)**2)
            ridge=np.exp(-(x/.126)**2-((y+.275)/.16)**2)
            vault=np.exp(-((y-.444)/.235)**2-(x/.421)**4)
            # Sebum response is local. The central brow, nose and top of
            # the cheek reflect the moving key more strongly than the jaw.
            rough-=front*(.106*plane+.125*ridge+.117*vault)
            rough+=front*brow*.108
            rough=np.clip(rough,.336,.797)
        orm[r][ind]=np.stack([np.clip(ao,.38,1.),rough,np.zeros(len(y))],-1)*255
    for k,data in [('base',albedo),('normal',normal),('orm',orm)]:
        im=Image.fromarray(pad(data,valid))
        if k in ['base','normal']:im.save(out/(k+'.jpg'),quality=97,subsampling=0)
        else:im.resize((1536,1536),Image.Resampling.LANCZOS).save(out/(k+'.png'),compress_level=2)
    print(fit.d.name,'skin bake',size,'tone',tone,'occupancy',round(valid.mean(),3),flush=True)

def iris_balance(pigment,strength=1.):
    """Keep the red correction for warm irises off green and grey stroma.

    Both hazel and green can have a large red/blue difference. Confirm
    the direction with the measured red/green difference before reducing
    the green channel. A grey-green iris photographed in warm light also
    passes that test. Its recipe can lower `irisWarmth`.
    """
    red,green,blue=np.asarray(pigment,dtype=float)
    warm=np.clip((red-blue)/30.,0.,1.)*ramp(-4.,2.,red-green)*np.clip(strength,0.,1.)
    return np.float32([1.028,1.009,.966])-warm*np.float32([.034,.122,.191])


def iris(fit,out):
    N=1024
    Y,X=np.mgrid[-1:1:N*1j,-1:1:N*1j]
    angle=np.arctan2(Y,X)
    pupil=fit.pts[473]; ref=read(fit.d/'front.png')
    crop=sample(ref,pupil+np.stack([X,Y],-1)*fit.scale*.171)
    limbus=.36
    optics=None
    if fit.identity:
        from pupil import settings
        optics=settings(fit)
        limbus=optics['radius']*.9725/16.785715
    # The unwrapped optical disk covers 33.57 x 31.43 model millimetres.
    # Compensate for that non-square sampling footprint.
    radialY=Y*(31.42857/33.57143) if optics else Y
    radius=np.hypot(X,radialY)/limbus
    rng=np.random.default_rng(42)
    # Synthesize a fibre field from the unobstructed lower iris, without camera reflections.
    def ring(freq):
        a=rng.standard_normal(freq)
        return np.interp(angle,np.linspace(-np.pi,np.pi,freq),a)
    src=crop[(radius>.48)&(radius<.91)&(Y>.015)]
    rgb=np.median(src,0)
    # The visible, unoccluded iris sets the colour independently of grooming.
    if optics and optics.get('color'):rgb=np.asarray(optics['color'],float)
    rgb=np.clip(np.nan_to_num(rgb,nan=67.),14.,172.)
    ridge=ring(310)*.17+ring(139)*.13+ring(69)*.09
    fibers=1+ridge+np.sin(radius*32+4*ring(140))*.1
    band=1-.67*ramp(.79,1,radius)+.26*ramp(.77,.39,radius)
    iris=rgb*(fibers*band)[:,:,None]
    iris=iris*ramp(.375,.425,radius)[:,:,None]+[5,3,2]
    if (fit.d/'stroma.png').exists():
        stroma=read(fit.d/'stroma.png')
        sy,sx=np.where(stroma.max(2)<188)
        origin=np.array([sx.min()+sx.max(),sy.min()+sy.max()])*.5
        R=.5*min(np.ptp(sx),np.ptp(sy))
        coords=np.stack([X,radialY],-1)/(limbus*1.028)
        if optics:
            # Locate the pupil within the generated, reflection-free
            # stroma independently of the portrait measurement. A radial
            # warp preserves radial fibres and the outer limbal border.
            q=np.arange(.12,.59,.003)
            theta=np.linspace(0,2*np.pi,160,endpoint=False)
            arc=np.c_[np.cos(theta),np.sin(theta)]
            circles=sample(stroma,origin+q[:,None,None]*R*arc)
            luma=np.median(circles.mean(2),axis=1)
            native=q[np.argmax(np.gradient(blur(luma.astype('f')[:,None],1.6).ravel()))]
            # The curved tear film magnifies the central pupil. Compensate
            # the disk before refraction so its *visible* radius is fitted.
            target=np.clip(.910*optics['pupil']/optics['radius'],.17,.54)
            offset=np.array(optics['pupilShift'])*[1.,-1.]/optics['radius']
            coords-=offset*ramp(.918,.467,np.linalg.norm(coords,axis=-1))[:,:,None]
            dist=np.linalg.norm(coords,axis=-1)
            corrected=np.interp(dist,[0.,target,1.],[0.,native,1.])
            coords*=np.where(dist<1.,corrected/np.maximum(dist,1.e-6),1.)[:,:,None]
        iris=sample(stroma,origin+coords*R).astype('f')*(1-.5*ramp(.86,1,radius)[:,:,None])
    # Tapering capillaries and soft, uneven pigmentation of the conjunctiva.
    # Limit the red channels to a sparse network that fades before the limbus.
    blood=ramp(.29,.79,abs(X))
    path=np.zeros((N,N),'uint8')
    for s in (1,-1):
        for _ in range(53):
            root=np.array([s*rng.uniform(.68,.95),rng.uniform(-.67,.67)])
            pts=[root]
            direction=np.array([-s*.027,rng.uniform(-.018,.018)])
            for j in range(int(rng.integers(10,21))):
                direction=.68*direction+.32*np.array([-s*.027,rng.normal(0,.028)])
                end=pts[-1]+direction
                if np.linalg.norm(end)<.375:break
                pts.append(end)
                if j%5==1:
                    spur=np.array([end,end+direction*2+[0,rng.normal(-.015,.026)],end+direction*3+[0,rng.normal(-.056,.017)]])
                    cv2.polylines(path,[((spur+1)*N/2).astype('i')],False,112,1,cv2.LINE_AA)
            cv2.polylines(path,[((np.array(pts)+1)*N/2).astype('i')],False,int(rng.integers(105,239)),1,cv2.LINE_AA)
    # Thin terminal vessels have a local reddish penumbra. Decouple
    # their width in millimetres from texture and render resolution.
    pitch=N/33.57143
    vessel=path.astype('f')/255
    vein=blur(vessel,.026*pitch)*1.95+blur(vessel,.102*pitch)*1.15
    cloud=rng.normal(size=X.shape).astype('f')
    marbling=blur(cloud,.37*pitch)*127.+blur(cloud,.081*pitch)*28.
    white=np.array([201,190,175])-(blood[:,:,None]*[12,52,55]+vein[:,:,None]*[24,86,75])+marbling[:,:,None]
    blend=(ramp(.924,1.086,radius) if optics else ramp(.96,1.045,radius))[:,:,None]
    shadow=(.75+.25*ramp(-.34,.097,Y))*(1-.27*ramp(.35,.8,abs(X)))
    # The neutral stroma texture has no camera shadow. Keep a single scalar
    # attenuation and recover the pigment independently per observed channel.
    iris*=.867
    if fit.identity:
        # Keep the primary catchlight in the live material. Estimate the
        # limbal colour from the stroma with a neutral grey admixture.
        grey=iris@np.array([.30,.59,.11])
        iris+=(grey[:,:,None]-iris)*(.17+.14*fit.cfg['age'])
        iris*=.925+.08*(1.-fit.cfg['age'])
        if optics.get('color'):
            # Estimate dye from the visible stroma. Keep tonal structure
            # and soften changes where the black pupil meets its border.
            pigment=np.float32(optics['color'])
            patch=(radius>.46)&(radius<.84)
            observed=np.median(iris[patch],0)
            gain=np.clip((pigment+1.)*np.float32([1.23,1.26,1.29])/(observed+1.),.78,1.5)
            iris*=1.+.91*(gain-1.)
            iris*=iris_balance(pigment,fit.cfg.get('irisWarmth',1.))
            # Give the limbus a broad pigmented band and irregular edge.
            # The normal map remains on the glossy surface of the cornea.
            border=radius+.012*ring(61)+.006*ring(127)
            iris*=1.-.225*ramp(.69,.976,border)[:,:,None]
            iris+=np.float32([2.5,4.2,6.7])*(1.-ramp(.2,.48,radius))[:,:,None]
        blend=ramp(.915,1.112,border)[:,:,None]
        white+=np.array([-2.,6.,11.])
        # Veins are most apparent toward the canthi, under a fine layer
        # of diffuse tissue rather than uniformly red to the limbus.
        white+=(1.-ramp(.31,.77,abs(X)))[:,:,None]*vein[:,:,None]*[12.,46.,42.]
    save(out/'iris.png',(iris*(1-blend)+white*blend)*shadow[:,:,None])
    print('iris source',np.median(src,0))

if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:
        fit=conform(name)
        j,_=skeleton(fit.v)
        h=head_mesh(fit,face_shapes(fit),j)
        out=ROOT/'sources'/name/'maps'
        bake_head(fit,h,out)
        iris(fit,out)
