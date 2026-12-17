"""Mirror the viewer's instanced filaments and constrain their motion in head space."""
import numpy as np
from scipy.ndimage import minimum_filter1d,gaussian_filter1d
from base import unit,ramp


def random_hair(key):
    # Integer mixing in both GLSL and NumPy keeps GPU and offline lane IDs
    # identical. Convert only the most significant 24 bits to a float.
    key=np.asarray(key,dtype=np.uint32)
    key=(key^(key>>16))*np.uint32(0x7feb352d)
    key=(key^(key>>15))*np.uint32(0x846ca68b)
    key=key^(key>>16)
    return (key>>8).astype('f')*np.float32(1./16777216.)


def copies(style):
    return 12 if style=='swept' else 10


def fibres(p,flow,uv,settings,style,ids):
    """Yield the centre line of each real-time filament in millimetres."""
    half=(p[:,:,1]-p[:,:,0])*.5
    center=p.mean(2)
    cross=np.cross(half,unit(flow))
    axis=cross/np.maximum(np.linalg.norm(cross,axis=-1,keepdims=True),1.e-5)
    room,shade,span=settings.transpose(2,0,1)
    t=uv[:,:,1]
    fine=np.where(uv[:,:,0]>=.625,.51,1.)
    spread=.78+(.55-.58*t)*room
    for j in range(copies(style)):
        seed=((ids[:,None]+1)*13+j)*8
        phase=random_hair(seed+1)*6.283
        el=random_hair(seed+2)
        lane=random_hair(seed)*2-1
        frizz=np.sin(t*13+phase)*1.1+np.sin(t*23+6*phase)*.44
        lift=(el*el*3.7+frizz)*fine
        across=lane*spread+np.sin(phase+t*8)*(.08+.18*room)
        yield center+half*(span*across)[...,None]+axis*(lift*ramp(0,.13,t)*room)[...,None]


def interior(surf,p):
    """Two diagonal triangles per ribbon segment, including the transparent parts."""
    a,b,c,d=p[:,:-1,0].copy(),p[:,:-1,1].copy(),p[:,1:,1],p[:,1:,0]
    for x,y in ((a,d),(b,c)):
        direction=y[:,0]-x[:,0]
        x[:,0]+=direction*np.minimum(1.,.01/np.maximum(np.linalg.norm(direction,axis=1),1.e-5))[:,None]
    return (surf.sweep(a,b,c)==0)|(surf.sweep(a,c,d)==0)


def widen_intervals(segments):
    result=np.pad(segments,((0,0),(1,0)),constant_values=1.)
    result[:,:-1]=np.minimum(result[:,:-1],segments)
    return result


def limit_caps(surf,p,delta):
    """Close the signed swept edge tests with both faces of the swept prism."""
    ids=np.arange(len(p))
    for step in range(10):
        d=delta[ids,:,None]
        q=p[ids]
        bad=interior(surf,q+d)|interior(surf,q-d)
        if not bad.any():return
        active=bad.any(1)
        ids=ids[active]
        step_down=np.where(bad[active],.55 if step<8 else 0.,1.)
        delta[ids]*=widen_intervals(step_down)[...,None]
    raise ValueError('A moving card face enters the head')


def fit(surf,p,flow,uv,settings,style,delta):
    """Retain free frizz. Where it clips, narrow just that stretch toward the guide."""
    from hair_contact import swept_edges
    ids=np.arange(len(p))
    for attempt in range(8):
        bad=np.zeros((len(ids),p.shape[1]-1),bool)
        safe=np.ones_like(bad,dtype='f')
        for q in fibres(p[ids],flow[ids],uv[ids],settings[ids],style,ids):
            bad|=surf.trace(q)>=0
            np.minimum(safe,swept_edges(surf,q,q,delta[ids]),out=safe)
        # Each component lies on the same wind axis. Decreasing response
        # at either end leaves the new region inside the tested trapezoid.
        limit=widen_intervals(safe)
        delta[ids]*=np.minimum(limit,gaussian_filter1d(limit,.95,axis=1))[...,None]
        if not bad.any():return
        active=bad.any(1)
        ids=ids[active]
        affected=minimum_filter1d(widen_intervals((~bad[active]).astype('f')),3,axis=1)
        settings[ids,:,0]*=affected
        if attempt:
            settings[ids,:,2]*=np.where(affected==0,.6 if attempt<5 else 0.,1.)
    raise ValueError('A close-up filament still enters the head')
