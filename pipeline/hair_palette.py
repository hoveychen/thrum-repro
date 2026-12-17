"""Estimate a diffuse base and a separate pale fibre fraction from isolated RGB.

The portrait contrast detector selects dark pixels. It cannot provide an
unbiased hair colour on its own for light or mixed hair. Four independent
interior estimates reduce the effect of a key light or a white background.
"""
import cv2
import numpy as np


def interior(rgb):
    """Measure the solid part of a view, omitting antialiased edges and flyaways."""
    h,w=rgb.shape[:2]
    width=min(640,w)
    if w>width:
        rgb=cv2.resize(rgb,(width,round(h*width/w)),interpolation=cv2.INTER_AREA)
    # The isolation prompt requests a neutral white background. Use the
    # same separation as the guide fit, with room for light, opaque hairs.
    y=rgb.mean(-1)
    margin=max(2,round(width*.008))
    solid=cv2.erode((y<215).astype('uint8'),np.ones((2*margin+1,)*2,'uint8'),borderValue=0)>0
    if not .005<solid.mean()<.78:return None
    samples=rgb[solid].astype('f')
    value=samples.mean(1)
    chroma=np.ptp(samples,axis=1)/np.maximum(1,samples.max(1))
    # Smooth thresholds keep the estimate stable across small changes to
    # white balance. Strongly coloured highlights do not vote for silver.
    pale=np.clip((value-84.)/32.,0,1)*np.clip((.19-chroma)/.07,0,1)
    return dict(pale=float(pale.mean()),mid=float(np.median(value)),
                diffuse=np.median(samples,axis=0),
                shade=np.percentile(samples,35,axis=0))


def multiview(sheet):
    """Combine four views with equal weights, independent of their apparent size."""
    h,w=np.asarray(sheet.shape[:2])//2
    views=[interior(sheet[i*h:(i+1)*h,j*w:(j+1)*w]) for i in range(2) for j in range(2)]
    valid=[v for v in views if v is not None]
    if len(valid)<3:return None
    fractions=[v['pale'] for v in valid]
    # One bright rim, even over an entire side, is weak evidence. Demand
    # support in at least three quadrants for the second pigment population.
    silver=float(np.median(fractions)) if sum(x>=.04 for x in fractions)>=3 else 0.
    mix=min(1.,silver/.20)
    base=np.median([(1.-mix)*v['diffuse']+mix*v['shade'] for v in valid],axis=0)
    return dict(base=base.round().astype(int).tolist(),silver=round(silver,4),
                medianLuma=round(float(np.median([v['mid'] for v in valid])),2),
                paleByView=[round(v['pale'],4) if v else None for v in views])


def diffuse_colour(shade,confidence):
    """Neutral glints lift the darkest channels most in a saturated fibre.

    Recover some of that lost colour before the renderer adds both glints
    again. Bound the inversion to a fraction of the existing dark channel.
    Never tint a grey or correct an already bright, mixed-silver sample.
    """
    a=np.asarray(shade,float)
    span=np.ptp(a)
    chroma=span/max(1.,a.max())
    valid=np.clip((chroma-.34)/.36,0.,1.)*np.clip((184.-a.max())/64.,0.,1.)
    rel=(a-a.min())/max(1.,span)
    # The secondary lobe is filtered by the fibre. Removing a neutral
    # contribution from the middle channel as well pushes a saturated
    # pigment towards its strongest primary in the final render.
    tint=.06*a.max()*rel**2-.63*a.min()*(1.-rel)**5
    tint+=.049*span*4.*rel*(1.-rel)
    return np.clip(a+confidence*valid*tint,0.,255.)


def resolve(d,cfg,photo):
    """Keep the request in the recipe and return actual numeric shader parameters."""
    rgb=photo['medianColor'] or [56,38,29]
    silver=cfg['silver']
    auto_base=cfg['color']=='auto'
    measured=None
    if cfg['volume'] and (auto_base or silver=='auto'):
        from raster import read
        measured=multiview(read(d/'hair/views.png'))
    if silver=='auto':silver=measured['silver'] if measured else 0.
    if not auto_base:
        rgb=list(bytes.fromhex(cfg['color'][1:]))
    elif measured:
        # Keep a trustworthy mask in the loop. A dark-only selection can
        # exclude almost all the light hair, so use the isolated views there.
        rgb=measured['base']
        if photo['method']=='Nano Banana mask' and photo['medianColor']:
            rgb=np.rint(.55*np.array(rgb)+.45*np.array(photo['medianColor'])).astype(int).tolist()
            # The strand material adds its own two highlights. A diffuse
            # estimate from the darker interior of a masked portrait avoids
            # baking either a specular band or the bright isolation backdrop.
            from portrait_capture import photographic
            if photographic(d) and (d/'hairmask.png').is_file():
                b,g,r=cv2.split(cv2.imread(str(d/'hairmask.png')))
                mask=(b>155)&(g<105)&(r>155)
                edge=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)
                solid=edge>.012*min(edge.shape)
                if solid.sum()>.01*solid.size:
                    # The groom now occludes its own interior, so the
                    # darkest third would count the lock's shadow twice.
                    # Stay below the median to exclude the two glints.
                    shade=np.percentile(read(d/'concept.png')[solid],42,axis=0)
                    support=float(np.clip((.37-silver)/.32,0.,1.))
                    base=np.array(rgb)
                    shade=np.maximum(.68*base,shade)
                    diffuse=base+support*(np.minimum(shade,base)-base)
                    rgb=np.rint(diffuse_colour(diffuse,support)).astype(int).tolist()
                    measured['portraitShade']=shade.round(2).tolist()
    if measured:
        photo['palette']=dict(**measured,resolvedColor=rgb,resolvedSilver=silver)
    return rgb,silver


def regional(s,roots):
    """Slow correlated pigment changes across locks, in scalp coordinates."""
    x,y,z=((roots-s.center)/s.axes).T
    phase=(s.cfg['seed']%997)*.017
    band=.55*np.sin(8*x+5*y+phase)+.45*np.cos(11*z-7*y+phase)
    temple=np.clip((abs(x)-.46)*2.1,0.,1.)*np.clip((z+.52)*2.,0.,1.)*np.clip(1.-y,0.,1.)
    return .13*band+s.cfg['silver']*(temple-.18)


def pigment_samples(s,cloud):
    """Positive values for base hairs, negative for silver. Preserve the requested fraction."""
    roots=cloud.positions[:,0]
    region=regional(s,roots)
    rng=np.random.default_rng(s.cfg['seed']+713)
    value=np.clip(rng.random(len(roots))+.56*region,.001,1.)
    if s.cfg.get('color')=='auto' and s.cfg.get('volume'):
        from hair_comb import sample_tone
        rank=sample_tone(s,cloud)
        if rank is not None:
            ids=np.flatnonzero(rank!=0.)
            order=np.argsort(value[ids]+.865*rank[ids],kind='stable')
            value[ids[order]]=np.sort(value[ids])
    count=round(s.cfg['silver']*len(roots))
    if count:
        selected=np.argsort(rng.random(len(roots))+region,kind='stable')[-count:]
        value[selected]*=-1
    return value.astype('<f4')
