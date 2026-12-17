"""Broad-band inverse lighting for a portrait. All colours are sRGB 0..255.

A cheap analytic approximation to the reference rig, used off-line on the
*visible* surface. The delivered diffuse map is independent of camera and
view direction. Do not solve irradiance from a single specular hotspot.
"""
import numpy as np
from base import unit

LUMA=np.float32([.2126,.7152,.0722])
# A reference meter for flat-lit portrait captures. Compare against new
# lighting measurements with scripts/fit_lighting.py after a rig change.
KEY=(.857,.67,1.)
PANEL=(4.339,(1.,.861,.758))
BOUNCE=(((-3.,1.,2.),.792,(.77,.855,1.)),
        ((-3.,2.,-3.),.423,(1.,.88,.73)),
        ((2.,.4,-1.7),.424,(.38,.58,1.)))


def illuminate(surface,detail,albedo,roughness,key=KEY,side=1):
    """Return separate estimates of linear diffuse and reflected energy.

    A broad panel is convolved with the surface lobe. Secondary bounce
    lights have only weak reflections. Exclude cast shadows, where a local
    model cannot estimate incident energy from a surface normal alone.
    """
    direction=unit(np.float32(key))
    eye=np.float32([0.,0.,1.])
    soft=unit(detail*.64+surface*.36)
    rad=np.zeros_like(surface)
    spec=np.zeros_like(rad)
    width=np.clip(roughness[:,None],.28,1.)**4
    view=detail[:,2:3].clip(.02,1.)
    for i,(l,k,c) in enumerate(((direction,*PANEL),*BOUNCE)):
        l=unit(np.float32(l))*np.float32([side,1.,1.])
        inc=(detail@l)[:,None]
        broad=(surface@l)[:,None]
        wrap=np.float32([.32,.147,.097])
        surf=inc+(broad-inc)*np.float32([.55,.28,.14])
        diffuse=np.maximum(0,(surf+wrap)/(1.+wrap))**1.11
        energy=np.float32(c)*k
        rad+=energy*(.88*diffuse+.12*np.maximum(0.,inc))
        h=unit(l+eye)
        cosine=(detail@h)[:,None].clip(0,1)
        ni=inc.clip(.02,1)
        micro=width/(np.pi*(1+(width-1)*cosine**2)**2)
        visible=.5/(ni*np.sqrt(width+(1-width)*view**2)+view*np.sqrt(width+(1-width)*ni**2))
        micro*=visible*(.04+.96*max(0.,1-h[2])**5)
        wide=0.
        if i==0:
            cos=(soft@h)[:,None].clip(.001,1)**2
            shape=.042+.73*width
            wide=np.exp((cos-1)/np.maximum(.001,cos*shape))/(np.pi*shape*cos*cos+.0006)
            wide*=.04/(4*(.34+.66*soft[:,2:3].clip(0,1))*(.34+.66*(soft@l)[:,None].clip(0,1)))
        spec+=energy*np.maximum(inc,0)*((.42 if i==0 else .16)*micro+.97*wide)
    bounce=np.float32([.870,.834,.825])
    colour=np.clip(albedo/255.,0.,1.)**2.2
    return colour*((rad+bounce)*.953/np.pi),spec*1.358*.876/(1.+spec*.561)


def display(p):
    """Smooth approximation to the grade over the exposed skin range.

    Use a monotone curve over luminance and a shoulder on chroma. Its
    derivative gives an exposure correction in the input material domain.
    """
    y=np.maximum(.00001,p@LUMA)
    s=y**1.11
    gray=255.*np.sqrt(s/(.543+s))
    chroma=(p/y[:,None]).clip(0.,5.)**.342
    hue=(chroma/np.maximum(.0001,(chroma@LUMA)[:,None])-1.)*(1.62-gray[:,None]/255.)+1.
    return hue*gray[:,None]

def capture(fit):
    """Estimate the dominant side, independently on three paired skin areas.

    The two cheeks and the upper forehead must agree before the standard
    rig changes sides. A local mark, facial hair or one covered eye cannot
    invert a lighting study on its own. This is a lighting prior only.
    """
    if hasattr(fit,'panel_measurement'):return fit.panel_measurement
    from raster import read,sample
    if not fit.studies or 'neutral' not in fit.studies:return dict(side=1,confidence=0.)
    study=fit.studies['neutral']
    M=np.asarray(study['matrix'])
    photo=read(fit.d/study['source']).astype('f')@LUMA
    patches={}
    for key,x,y,dx,dy in [('forehead',28.,39.,18.,12.),('cheek',37.,-27.,10.,7.),
                          ('temple',45.,13.,8.,5.)]:
        b,a=np.mgrid[-dy:dy+.1:.4,-dx:dx+.1:.4]
        left,right=[sample(photo,(np.stack([(x+a)*s,y+b],2)-M[2])@np.linalg.inv(M[:2])) for s in (-1,1)]
        mid=(left>18.)&(right>18.)&(left<240.)&(right<240.)
        if mid.mean()>.5:patches[key]=round(float(np.median((right-left)[mid])),2)
    diff=float(np.median(list(patches.values()))) if len(patches)>=2 else 0.
    side=-1 if diff<-8 and sum(v<-8 for v in patches.values())>=2 else 1
    confidence=np.clip(abs(diff)/31.,0.,1.)*sum(v*side>4 for v in patches.values())/3.
    fit.panel_measurement=dict(side=side,confidence=round(float(confidence),3),rightMinusLeft=patches)
    return fit.panel_measurement

