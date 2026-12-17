"""Reproject closed eyelid color and signed expression relief into the face UV."""
from bake import *
from scipy.fft import rfft2,irfft2
from scipy.interpolate import RBFInterpolator

def relief(fit,k):
    folder=fit.d/'performance' if k=='full' else fit.d
    src=read(folder/(k+'-normal.png')).astype('f')/127.5-1
    # In the prompt encoding red decreases with nx, green increases with ny.
    # Integrate the measured slopes with a screened Poisson filter. Suppress
    # frequencies below wrinkle scale so the rig remains responsible for form.
    dx=src[:,:,0]/np.maximum(.35,src[:,:,2])
    dy=src[:,:,1]/np.maximum(.35,src[:,:,2])
    h,w=dx.shape
    u,v=np.meshgrid(np.fft.rfftfreq(w)*2*np.pi,np.fft.fftfreq(h)*2*np.pi)
    g=(-1j*u*rfft2(dx)-1j*v*rfft2(dy))/(u*u+v*v+.016)
    hgt=irfft2(g).astype('f')
    skin=cv2.cvtColor(read(folder/(k+'.png')),cv2.COLOR_RGB2GRAY).astype('f')
    return (hgt-blur(hgt,10))*.71+(blur(skin,1.35)-blur(skin,9))*.018

def contact_field(fit,mesh):
    """Where the upper tarsus and lashes shade the lower margin at closure."""
    from palpebral import chart
    field=np.zeros(len(mesh.v),'f')
    for center,radius,ring in fit.eyes:
        ids=chart(mesh,ring,center,0)
        layer=np.arange(len(ids))[:,None]
        # The lower margin turns toward the light when the lids meet. It
        # sits directly under the upper lashes and cannot see the full key.
        phase=np.arange(ids.shape[1])/2.
        bottom=(phase>13).astype(float)
        cover=.76*ramp(6.7,1.5,layer)*(1.-bottom)+ramp(9.4,3.8,layer)*bottom
        reach=ramp(.45,3.,np.minimum(abs(phase-13.),abs((phase+14.)%28.-14.)))
        field[ids]=cover*(.33+.67*reach)
    return field


def bake_folds(fit,mesh,out):
    N=2048
    pos,uv,n,t,hand,f,vi=mesh.frame()
    q,b,_=raster(np.c_[uv*[N,-N]+[-.5,N-.5],np.ones(len(uv))],f,N)
    ok=q>=0
    data=np.full((N,N,4),128,'uint8')
    lid=np.zeros_like(data)
    close=read(fit.d/'closed.png')
    closed=landmarks(fit.d,'closed')
    delta=(mesh.shapes['eyeBlinkLeft']+mesh.shapes['eyeBlinkRight'])[vi]
    # Reference frames are registered to neutral using projected anatomical points.
    fields=[]
    plate=None
    pressure=contact_field(fit,mesh)[vi] if fit.identity else None
    if fit.identity:
        from articulation import pose_weights,normalised
        from commissure import solve,distance
        from character_fit import value
        from closure import BlinkPlate
        plate=BlinkPlate(fit,mesh,close) if 'blink' in fit.studies else None
        from ocular_folds import OrbitalFolds
        orbit=OrbitalFolds(fit,mesh,vi)
        smile='full' if 'full' in fit.studies else 'stretch'
        trace=solve(fit,smile)
        creaseGain=value(fit,'softTissue.creaseGain',1.)
        for k in ['compress','stretch',smile]:
            # Use the deformation exported for this exact pose, so a moving
            # cheek samples the wrinkle under the correct expression camera.
            weights=pose_weights()[k]
            posed=pos+sum(d[vi]*weights[key] for key,d in mesh.shapes.items() if key in weights)
            src=relief(fit,k)
            study=fit.studies[k]
            M=np.array(study.get('mouthMatrix',study['matrix']) if k=='full' else study['matrix'])
            fields.append((src,normalised(fit,posed),np.linalg.inv(M[:2]),M[2]))
    for k in ([] if fit.identity else ['compress','stretch']):
        src=relief(fit,k)
        p0=fit.pts[:468];p1=landmarks(fit.d,k)[:468]
        ix=[4,6,168,10,151,9,8,2,61,291,0,17,93,323,454,234,356,127,33,133,362,263,152,55,285,70,300,105,334,50,280,98,327,397,172]
        model=RBFInterpolator(p0[ix],(p1-p0)[ix],smoothing=2300)
        gx,gy=np.meshgrid(np.arange(128)*16+7.5,np.arange(128)*16+7.5)
        flow=model(np.c_[gx.ravel(),gy.ravel()]).reshape(128,128,2)
        fields.append((src,cv2.resize(flow.astype('f'),(2048,2048),interpolation=cv2.INTER_CUBIC)))
    for start in range(0,N,100):
        r=slice(start,start+100);mask=ok[r]
        if not mask.any():continue
        hit=q[r][mask];bar=b[r][mask]
        xyz=interp(pos,f,hit,bar)
        proj=fit.pixels(xyz)
        x,y,z=xyz.T;x=abs(x);y=y-fit.eye_y
        weight=ramp(fit.eye_z-.326,fit.eye_z-.12,z)
        if fit.identity:
            points=[interp(p,f,hit,bar) for src,p,a,h in fields]
            c,s,sm=[sample(src,(p[:,:2]-bias)@inv) for p,(src,_,inv,bias) in zip(points,fields)]
        else:c,s=[sample(src,proj+sample(flow,proj)) for src,flow in fields]
        # Localized expression intensities. Mid-grey is zero displacement.
        glab=np.maximum(np.exp(-(x/.18)**2-((y-.109)/.22)**2),
                        .8*np.exp(-(x/.185)**2-((y+.13)/.114)**2))
        canthus=np.exp(-((x-.468)/.142)**2-((y+.062)/.144)**2)
        canthus=np.maximum(canthus,.78*np.exp(-((x-.307)/.148)**2-((y+.125)/.071)**2))
        brow=np.exp(-(x/.44)**4-((y-.365)/.195)**2)
        cheek=np.exp(-((x-.289)/.131)**2-((y+.529)/.197)**2)
        glab*=ramp(.132,.066,x)+ramp(.066,.132,x)*ramp(.016,.095,abs(y))
        canthus*=ramp(.056,.097,abs(y))+ramp(.097,.056,abs(y))*ramp(.414,.48,x)
        signal=np.stack([glab*c,canthus*c,brow*s,cheek*s],-1)
        if fit.identity:
            signed,confidence,contrast,spread=distance(trace,points[-1],details=True)
            # Width and taper come from the registered brightness profile
            # across each point of the fold, including the return below it.
            width=.52+.65*spread
            groove=np.exp(-(signed/width)**2)
            outer=np.exp(-((signed-.08)/(1.31+2.32*spread))**2)
            roll=np.exp(-((signed-3.)/2.63)**2)
            depth=np.clip(1.25*contrast,0.,1.05)
            shoulder=np.minimum(.75*depth,.83*spread)
            profile=confidence*((shoulder-depth)*groove-shoulder*outer+.089*depth*roll)
            near=np.exp(-(signed/7.9)**2)
            surround=near*confidence
            # Soften local shading high frequencies away from the sulcus.
            # No permanent valley on the moving corner or across the lip.
            surface=np.clip(sm,-.95,.95)
            eye_zone=canthus*ramp(.087,.192,-y)
            signal[:,3]=creaseGain*(profile+.21*surround*surface+.27*eye_zone*surface)
            # The smile and compression fields have different paths around
            # the lateral canthus. Use both observations, attenuating nasal
            # compression so the glabella can wrinkle without a nose scrunch.
            signal[:,1]=canthus*(.82*c+.38*surface)*creaseGain
            orbit.apply(signal,x,y,z-fit.eye_z,f,hit,bar,creaseGain)
            signal[:,0]*=creaseGain*(.56+.51*ramp(-.04,.125,y))
            signal[:,2]*=creaseGain
            from orbital_landmarks import pigment
            shield=pigment(fit,'neutral',(xyz-[0,fit.eye_y,fit.eye_z])*100.)
            weight=ramp(fit.eye_z-.43,fit.eye_z-.19,z)*(1.-shield)
        data[r][mask]=np.clip(128+115*weight[:,None]*signal,3,253)
        posed=xyz+interp(delta,f,hit,bar)
        if plate is not None:
            rgba=plate.project(posed)
        else:
            deformed=fit.pixels(posed)
            projected=np.zeros_like(deformed)
            for side,inner,outer,top,bot in [(1,362,263,386,374),(-1,133,33,159,145)]:
                region=side*xyz[:,0]>=0
                eye=fit.eyes[0 if side==1 else 1]
                rim=fit.pixels(fit.v[eye[2]])
                wx=(deformed[region,0]-rim[:,0].min())/np.ptp(rim[:,0])
                a1,a2=sorted([closed[inner,0],closed[outer,0]])
                projected[region,0]=a1+(a2-a1)*wx
                anchor=fit.pixels(eye[0][None,:])[0,1]+.033*fit.scale
                projected[region,1]=deformed[region,1]-anchor+(closed[top,1]+closed[bot,1])*.5
            rgba=sample(close,projected,cv2.INTER_CUBIC)
        alpha=np.exp(-((x-.304)/.172)**6-(y/.106)**4)*weight
        if pressure is not None:
            contact=interp(pressure[:,None],f,hit,bar).ravel()
            # 0..153 is eyelid coverage. 153..255 is contact at full
            # coverage. This is decoded before blending the blink colour.
            alpha=.6*np.maximum(alpha,ramp(0.,.12,contact))+.4*contact
        lid[r][mask]=np.c_[rgba,np.clip(alpha,0,1)*255].astype('uint8')
    if fit.identity:
        from filament_detail import pack
        pack(fit,data,out)
    Image.fromarray(data).save(out/'wrinkles.png',compress_level=2)
    # Pad the lid boundary for mipmaps, discard hidden RGB elsewhere.
    empty=cv2.dilate(lid[:,:,3],np.ones((15,15),'uint8'))==0
    lid[empty]=0
    Image.fromarray(lid).save(out/'blink.png',compress_level=2)
    (out/'blink-format.txt').write_text('contact' if pressure is not None else 'coverage')
    print(fit.d.name,'expressive skin',np.round(np.std(data.astype('f'),(0,1)),2),flush=True)

if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:
        fit=conform(name)
        j,_=skeleton(fit.v)
        bake_folds(fit,head_mesh(fit,face_shapes(fit),j),fit.d/'maps')
