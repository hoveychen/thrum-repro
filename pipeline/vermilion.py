"""Bind photographed lip colour and normal residuals to the moving UV surface.
Eight full tiles cover rest and broad expressions. A narrow row holds six
speech shapes, parted lips and surprise. The two maps contain albedo /
coverage and tangent normal / surface moisture respectively.
No enamel or cavity pixels are sampled onto skin.
"""
import numpy as np
from PIL import Image
import cv2,json,sys
from pathlib import Path
from base import unit,ramp,normals
from raster import read,raster,sample,interp
from articulation import pose_weights,normalised
from observations import SAMPLES
from capture_set import SPEECH
from bake import blur

START=np.float32([.385,.555])
SPAN=.23
SIZE=1024
STATES=('neutral','full','stretch','laugh','pucker','gentle','jaw','closedSmile')
VOICE=tuple(SPEECH)+('parted','surprise')

def pack(layers):
    """The first eight poses retain their original resolution and texel centres."""
    if len(layers) not in (8,16):raise ValueError('Incomplete lip atlas')
    rows=[np.hstack(layers[:4]),np.hstack(layers[4:8])]
    if len(layers)==16:
        # The canonical UVs are shared. Crop the central strip at native
        # resolution, retaining the fine ridges of the moving lip.
        s=layers[0].shape[0]
        if s%16:raise ValueError('Lip tiles must align to the UV crop')
        rows.append(np.hstack([x[5*s//16:13*s//16,s//4:3*s//4] for x in layers[8:]]))
    return np.vstack(rows)


def voice_fallback(confidence,albedo,normal):
    """Use the ordinary lip blend when a study supplies no reliable colour.

    In a confidently labelled view an empty tile is a bake failure and the
    audit should reject it. A low-confidence measurement is an explicit
    fallback, with zero weight for both shader inputs.
    """
    if confidence>=.55:return False
    s=len(albedo)
    def useful(layer):
        crop=layer[5*s//16:13*s//16,s//4:3*s//4,3]
        return np.count_nonzero(crop>=12)>=250
    if useful(albedo) and useful(normal):return False
    albedo[:]=0
    normal[:]=[128,128,255,0]
    return True


def high_frequency(fit,k,points):
    """Match the 4K study to its source crop. Keep only fine residuals.
    Reject mismatched edges so lip colour cannot transport a second tooth row.
    """
    folder=fit.d/'performance'
    plate=folder/'lip-detail.png'
    if not plate.is_file():return np.zeros(len(points)),np.zeros((len(points),2)),0.
    meta=json.loads((folder/'lips-0.json').read_text()).get(k)
    if meta is None:return np.zeros(len(points)),np.zeros((len(points),2)),0.
    x,y,r,b=meta['cell']
    X,Y,W,H=meta['box']
    with Image.open(plate) as im:
        high=np.array(im.crop((x*2,y*2,r*2,b*2)).convert('L'))
    with Image.open(folder/'lips-0.png') as im:low=np.array(im.crop((x,y,r,b)).convert('L'))
    lo=cv2.resize(high,(r-x,b-y),interpolation=cv2.INTER_AREA)
    flow=cv2.calcOpticalFlowFarneback(low,lo,None,.5,5,39,4,7,1.4,0)
    lookup=(points-[X,Y]+.5)*[(r-x)/(W-X),(b-y)/(H-Y)]-.5
    movement=sample(flow,lookup)
    warped=lookup+movement
    # Residual matched luminance decides whether to trust measured detail.
    a=sample(blur(low.astype('f'),3.),lookup)
    b0=sample(blur(lo.astype('f'),3.),warped)
    confidence=ramp(41.,12.,abs(a-b0))*ramp(68.,27.,np.linalg.norm(movement,axis=1))
    loc=(warped+.5)*2.-.5
    measured=high.astype('f')
    lines=blur(measured,.83)-blur(measured,5.79)
    micro=sample(lines,loc)
    g=blur(lines,1.04)
    slope=np.stack([cv2.Sobel(g,cv2.CV_32F,j,1-j) for j in (1,0)],axis=2)
    norm=sample(slope,loc)*[-.0029,.0029]
    return np.clip(micro,-17.,17.)*confidence,np.clip(norm,-.19,.19)*confidence[:,None],confidence

def atlas(fit,mesh,out):
    pos,uv,n,t,hand,f,vi=mesh.frame()
    p=normalised(fit,pos)
    coords=uv*[1,-1]+[0,1]
    uvpos=(coords-START)*(SIZE/SPAN)-.5
    q,b,_=raster(np.c_[uvpos,np.ones(len(uvpos))],f,SIZE)
    ok=q>=0
    hit=q[ok];bar=b[ok]
    sample_v=lambda array:interp(array,f,hit,bar)
    from perioral_light import NeutralBand
    neutral_skin=out/'skin.jpg'
    if not neutral_skin.is_file():neutral_skin=fit.d/'maps/skin.jpg'
    lighting=NeutralBand(neutral_skin,sample_v(coords))
    rest=sample_v(p)
    local=rest-normalised(fit,fit.v)[474]
    x,y,z=local.T
    valid=ramp(-34,-17,z)*ramp(44,34,abs(x))*ramp(28,16,abs(y))
    # The uv square is larger than the mouth. The additional ring lets a
    # cheek crease shade continuously without darkening the entire face.
    valid*=ramp(1.34,.92,np.hypot(x/35,y/20))
    valid*=ramp(.496,.429,np.max(abs(uvpos[f[hit]].mean(1)/SIZE-.5),axis=1))
    tangent=sample_v(t)
    h=sample_v(hand[:,None])
    result=[];normals_out=[]
    from mesh import normal_channels
    channels=normal_channels(mesh)
    voice=VOICE if all(k in fit.studies and fit.studies[k].get('mouth') for k in VOICE) else ()
    fallback={}
    for k in STATES+voice:
        pose=fit.studies[k]
        m=pose['mouth']
        w=pose_weights()[k]
        current=p.copy()
        g=n.copy()
        for key,d in mesh.shapes.items():
            if w.get(key,0)>.00001:
                current+=100*d[vi]*w[key]
                g+=channels[key][vi]*w[key]
        surf=unit(sample_v(g))
        X=unit(tangent-surf*np.sum(tangent*surf,axis=1,keepdims=True))
        Y=unit(np.cross(surf,X)*h)
        xyz=sample_v(current)
        M=np.array(pose.get('mouthMatrix',pose['matrix']))
        inverse=np.linalg.inv(M[:2])
        pix=lambda points:(points[:,:2]-M[2])@inverse
        _,_,depth=raster(np.c_[pix(current),current[:,2]],f,2048)
        vis=ramp(4.5,1.4,sample(depth,pix(xyz))-xyz[:,2])
        vis*=ramp(-.25,.12,surf[:,2])
        src=read(fit.d/pose['source'])
        field_file=fit.d/('normal.png' if k=='neutral' else 'stretch-normal.png' if k=='stretch' else 'performance/'+k+'-normal.png')
        if field_file.is_file():
            field=read(field_file).astype('f')/127.5-1
            field[:,:,0]*=-1.
            low=blur(field,2.4)
        else:
            # A local normal crop alone constrains only the high band.
            # Keep the low band on the posed mesh.
            field=low=None
        luma=cv2.cvtColor(src,cv2.COLOR_RGB2GRAY).astype('f')
        micro=blur(luma,1.4)-blur(luma,5.6)
        gradient=np.stack([cv2.Sobel(micro,cv2.CV_32F,a,1-a) for a in [1,0]],axis=2)
        u=(xyz[:,0]-.5*(m['left']+m['right']))/(.5*m['width'])
        outer,upper,lower,bottom=[np.interp(u,SAMPLES,curve) for curve in m['lips']]
        top=xyz[:,1]>=(upper+lower)*.5
        a=np.where(top,xyz[:,1]-upper,lower-xyz[:,1])
        height=np.maximum(.08,np.where(top,outer-upper,lower-bottom))
        distance=height-a
        lip=ramp(-.65,.67,distance)*ramp(1.055,.90,abs(u))
        # Steer rays just inside the surface. Keep appearance off the dark
        # occlusion line at contact and away from the adjacent bright crowns.
        # A hard nearest-row clamp extends a glint or a contact shadow
        # through the entire strip, producing rectangular marks as the lip
        # rolls out. Compress continuously into an inset band instead.
        gap=np.clip(height*.30,.37,1.28)
        sign=np.where(top,1.,-1.)
        band=np.clip(.27*height,.43,1.27)
        delta=np.minimum(9.,band*np.logaddexp((gap-a)/band,0))*ramp(1.05,.92,abs(u))
        loc=xyz.copy()
        loc[:,1]+=sign*delta
        points=pix(loc)
        source=sample(src,points).astype(float)
        fine,imperfections,certainty=high_frequency(fit,k,points)
        quality=ramp(.22,1.67,a)*ramp(1.085,.76,abs(u))
        if k=='neutral':
            # Follicles and fine vermilion furrows should follow the skin.
            # Only carry the band resolved in both states. The mapping
            # never reaches the teeth or transfers an old lip silhouette.
            confidence=lip*vis*quality*ramp(.68,2.1,distance)
            static=(confidence*fine,confidence[:,None]*imperfections)
        elif k in voice:
            gain=lip*ramp(.23,1.2,distance)
            fine=fine+.92*gain*static[0]
            imperfections=imperfections+.78*gain[:,None]*static[1]
        inner=1.-ramp(.42,2.1,a)
        # Exposed, wet mucosa picks up low frequency pigmentation from
        # several points across the adjacent dry lip, never the gap.
        q=loc.copy()
        q[:,1]+=sign*np.clip(.12*height,.2,1.04)
        base=sample(blur(src.astype('f'),8.9),pix(q))
        high_gain=.06+.94*quality
        # Attenuate cross-polarized broad lighting and specular peaks. The
        # lip reserve preserves fine variation without baking a dark seam.
        diffuse=sample(blur(src.astype('f'),3.6),points)
        means=np.mean(source,axis=1)
        high=np.clip(source-diffuse,-17,16)
        lightroll=ramp(147,221,means)*lip
        tone=diffuse+.86*high*high_gain[:,None]
        tone+=(base-tone)*(.87*inner)[:,None]
        tone-=lightroll[:,None]*np.clip(tone-138,0,54)*.28
        tone*=1.-(.065+.042*top[:,None])*lip[:,None]
        # Remove upper-lip shadow from the low-frequency albedo; highlights
        # are supplied by the rotating lights, with softer shadows in creases.
        tone+=(ramp(145,46,means)*lip*top)[:,None]*[13.,9.,8.]
        tone+=(lip*(~top))[:,None]*[5.,-2.,1.]
        # The lower return is in cast shadow in all the forward photos.
        # Estimate unshadowed pigmentation from the very same pose below
        # the two lip shoulders. Preserve pores, stubble and chroma locally.
        under=bottom-xyz[:,1]
        plane=(abs(u)<.68)&(abs(u)>.22)&(under>3.)&(under<7.)&(vis>.82)&(valid>.48)
        if plane.sum()>80:
            expected=np.percentile(diffuse[plane],67,axis=0)
            ambient=np.maximum(np.mean(expected),42.)
            loss=ramp(.97,.36,np.mean(base,axis=1)/ambient)
            return_mask=ramp(.99,.53,abs(u))*ramp(-1.3,1.18,under)*ramp(9.,4.,under)
            tone+=np.maximum(0.,expected-base)*(.81*loss*return_mask)[:,None]
        # The stronger pigment on the upper lip persists when stretched.
        tone*=1.-(.027*lip*top)[:,None]
        tone+=(high_gain*(.91+.15*lip)*fine)[:,None]
        # Reduce the magenta cast from the specular-removal pass in
        # commissures. Preserve the upper/lower difference in hue.
        # A closed contact can be finer than the semantic mask. Bind the
        # measured pigment break to its moving junction, fading it out with
        # the neutral atlas whenever the jaw opens.
        if k=='neutral' and 'seam' in m:
            line=m['seam']
            dy=xyz[:,1]-np.interp(xyz[:,0],line['x'],line['y'])
            shadow=np.interp(xyz[:,0],line['x'],line['contrast'])
            narrow=ramp(.72,.49,abs(u))*np.exp(-(dy/.98)**2)
            tone*=1.-(.37*narrow*shadow)[:,None]
        wet=inner*lip
        tone+=wet[:,None]*[2.,1.,1.]
        # Preserve resolved surface marks on the skin just outside the
        # lip. Do not copy the shadow across the edge of an incisor.
        surround=ramp(1.6,4.2,-distance)*ramp(12.,7.,-distance)*vis
        tone+=surround[:,None]*np.clip(.63*high+fine[:,None]*.32,-17.,17.)
        if k=='pucker':
            # Avoid a horizontal blade across the pressed seam. The rolled
            # pigment turns towards a moist, reddish contact in the middle.
            lip_band=np.clip(lip*(1.-ramp(.44,2.1,a)),0,1)
            tone+=lip_band[:,None]*[-7.,-11.,-5.]
        tone+=(lip*top)[:,None]*[1.,2.,3.]
        tone+=(lip*(~top))[:,None]*[-3.,1.,2.]
        if k in voice:
            # Remove the broad highlight from the up-facing roll. Preserve
            # the full local contrast of registered ridges on that roll.
            broad=base*.62+diffuse*.38
            ridge=ramp(1.5,4.,a)*ramp(.2,1.42,distance)
            # The upper roll faces away from the soft key. Compensate
            # the low band alone before relighting from the moving rig.
            tone+=(lip*(.088*top-.062*(~top)))[:,None]*broad
            tone+=ridge[:,None]*.32*high
        model=unit(sample(low,points)) if field is not None else surf.copy()
        if np.median((model[:,0]*surf[:,0])[valid>.5])<-.02:model[:,0]*=-1
        high_norm=np.clip(sample(field-low,points),-.18,.18) if field is not None else np.zeros_like(surf)
        slope=sample(gradient,points)*np.array([-.0023,.0023])
        dp=np.sum(model*surf,axis=1)
        weight=ramp(.04,.77,dp)*(.82-.12*lip)*(1.-.72*inner)
        # Keep individual ridges of the lip less severe under strain.
        ridges=(.72-.27*lip-(.12 if k!='neutral' else 0)*lip)*high_gain
        world=surf+np.clip(model-surf,-.61,.61)*weight[:,None]+high_norm*ridges[:,None]
        world[:,:2]+=np.clip(slope,-.108,.108)*(.74-.32*lip[:,None])*high_gain[:,None]
        from oral_fields import panel
        close=panel(fit,k)
        if close is not None:
            local,_,project=close
            fcoord=project(loc)
            slope_ref=sample(local-blur(local,3.8),fcoord)
            world+=np.clip(slope_ref,-.18,.18)*(.69*quality)[:,None]
        world[:,:2]+=imperfections*(.87*quality)[:,None]
        goal=unit(world)
        tangent_normal=unit(np.stack([np.sum(goal*v,axis=1) for v in (X,-Y,surf)],1))
        if k==STATES[0]:
            from follicles import Surface
            anchors=Surface(fit,ok,rest-normalised(fit,fit.v)[474],xyz,points,outer,bottom,vis)
        if k not in voice:lighting.transfer(tone,ok,vis*valid,distance,u,top)
        anchors.transfer(tone,tangent_normal,lip)
        color=np.clip(tone,0,255)
        moisture=lip*ramp(.04,1.26,a)*(.51+.37*ramp(8.,1.,a)+.15*(~top))
        moisture*=ramp(.89,.59,abs(u))*ramp(.14,.46,surf[:,2])
        moisture*=np.clip(.893+.0104*fine,.56,1.03)
        # The middle of a mouth is a true cavity, never a texture. Restrict
        # samples to an actual visible head surface and the photographed lip.
        selected=valid*vis*ramp(-4.,-1.6,a)
        cover=selected*(.975*lip+.76*(1-lip))
        if k=='neutral':cover*=.92
        if k in voice:
            # Keep the outer skin anchored to the higher-resolution
            # primary patches during speech. Attenuate uncertain labels.
            cover*=ramp(-2.2,-.12,distance)*ramp(1.08,.90,abs(u))
            cover*=ramp(.42,.82,m.get('confidence',0.))
        albedo=np.zeros((SIZE,SIZE,4),'B')
        nt=np.zeros_like(albedo);nt[:,:,:3]=[128,128,255]
        albedo[ok]=np.c_[color,cover*255].clip(0,255)
        nt[ok]=np.c_[tangent_normal*127.5+127.5,moisture*255].clip(0,255)
        # Avoid dark mip edges when neighbouring texels have zero coverage.
        albedo[:,:,3]=cv2.GaussianBlur(albedo[:,:,3],(0,0),1.01)
        nt[:,:,3]=cv2.GaussianBlur(nt[:,:,3],(0,0),1.16)
        albedo[albedo[:,:,3]==0]=0
        nt[albedo[:,:,3]==0]=[128,128,255,0]
        if k in voice and voice_fallback(m.get('confidence',0.),albedo,nt):
            fallback[k]=float(m.get('confidence',0.))
        result.append(albedo);normals_out.append(nt)
    out.mkdir(exist_ok=True,parents=True)
    for name,layers in [('labial',result),('labial-n',normals_out)]:
        merged=pack(layers)
        Image.fromarray(merged).save(out/(name+'.png'),compress_level=3)
    return dict(rect=[.385,.555,.23,.23],states=list(STATES),layout=[4,2],
                voiceRow=dict(states=list(voice),crop=[.25,.3125,.5,.5],tileSize=SIZE//2,offsetY=2*SIZE,fallback=fallback) if voice else None,albedo='labial.png',normal='labial-n.png',
                foldGain=.78+.17*fit.cfg['age'])

if __name__=='__main__':
    from anatomy import conform,face_shapes,skeleton,head_mesh
    from base import ROOT
    import shutil
    for name in sys.argv[1:]:
        fit=conform(name)
        j,_=skeleton(fit.v)
        m=head_mesh(fit,face_shapes(fit),j)
        out=ROOT/'web/public/characters'/name
        desc=atlas(fit,m,out)
        file=out/'asset.json'
        obj=json.loads(file.read_text())
        obj['lipAtlas']=desc
        file.write_text(json.dumps(obj,indent=2))
