"""Synthetic texture patches in a schematic pupil frame. No real portraits."""
import numpy as np
import cv2

CASES=('bare','cast-shadow','crease','freckles','stipple','glare','stray','moustache',
       'goatee','patch','sideburn','silver','pale','two-tone','stubble','full')


def fixture(kind,seed=713,lighting=0.,scale=1.):
    from beard import LIPS,OVAL,NOSE
    if kind not in CASES:raise ValueError(kind)
    rng=np.random.default_rng(seed)
    q=np.tile([360.,320.],(478,1))
    q[[468,473]]=[[219.375,26],[500.625,26]]
    # Ellipses for jaw, mouth and a simplified nose shield.
    t=np.linspace(np.pi,0.,len(OVAL))
    q[OVAL]=np.c_[360+300*np.cos(t),85+426*np.sin(t)]
    t=np.linspace(-np.pi,np.pi,len(LIPS),endpoint=False)
    q[LIPS]=np.c_[360+110*np.cos(t),322+31*np.sin(t)]
    t=np.linspace(0.,2*np.pi,len(NOSE),endpoint=False)
    q[NOSE]=np.c_[360+63*np.cos(t),187+42*np.sin(t)]
    q[13]=[360,322]
    y,x=np.indices((580,720),dtype='f')
    u=x-360
    # Draw lighting, sparse pores and a lip border independently of growth.
    grey=145.+14.*np.cos(x/135)+26*lighting*np.sin(x/158.+y/224.)
    grey+=rng.normal(0,2.4,x.shape)
    grey+=rng.normal(0,1.3,x.shape).astype('f')
    grey-=np.exp(-((y-320)/7)**2-(u/91)**4)*71.
    upper=(abs(u)<103)&(y>242+.22*abs(u))&(y<287+.05*abs(u))
    chin=(abs(u)<81)&(y>388)&(y<478)
    side=((abs(u)-174)**2/55**2+(y-313)**2/74**2)<1.
    wing=((u+231)**2/26**2+(y-203)**2/85**2)<1.
    lower=(y>361)&(y<475)&(abs(u)<119)
    zones={'moustache':upper,'goatee':upper|chin,'patch':side&(u>0),
           'sideburn':wing,'silver':chin|side,'pale':upper|chin,
           'two-tone':chin|side|upper,'stubble':side|lower,'full':upper|side|lower|wing}
    truth=zones.get(kind,np.zeros_like(x,bool))
    if kind=='cast-shadow':
        grey*=.42+.58/(1.+np.exp(np.clip((y-295-.23*u)/2.3,-25.,25.)))
    if kind=='crease':
        grey-=83.*np.exp(-((abs(u)-92-.37*(y-182))/2.7)**2-((y-262)/93)**2)
    if kind=='freckles':
        for px,py,r in rng.integers([0,102,1],[720,555,4],(1250,3)):
            cv2.circle(grey,(px,py),int(r),float(rng.uniform(66.,126.)),-1)
    if kind=='stipple':
        grey+=rng.normal(0,28.,x.shape)*cv2.GaussianBlur(chin.astype('f'),(0,0),4.)
    if kind=='glare':
        # A tangential highlight magnifies aligned pore texture on one
        # outer cheek. There are no individual strokes or changed hair
        # colour. The other cheek still measures a low noise floor.
        band=np.exp(-((x-560+.38*(y-177))/26.)**2-((y-189)/58.)**2)
        grain=rng.normal(size=x.shape).astype('f')
        aligned=cv2.GaussianBlur(grain,(0,0),sigmaX=.5,sigmaY=1.3)
        grey+=55.*band+(2.8+18.*band)*aligned/aligned.std()
    if kind=='stray':
        cv2.line(grey,(201,221),(145,367),35.,2)
        cv2.line(grey,(371,393),(394,484),242.,2)
    base=np.clip(grey,0,255).astype('B')
    if truth.any():
        is_light=kind in ('silver','pale')
        area=cv2.GaussianBlur(truth.astype('f'),(0,0),4.)
        if not is_light and kind!='stubble':base=(base*(1.-.33*area)).astype('B')
        if kind=='pale':base=np.clip(base.astype('f')+9.*area,0,255).astype('B')
        for py,px in np.argwhere(truth&(rng.uniform(size=x.shape)<.055)):
            light=is_light or (kind=='two-tone' and px>340)
            shade=rng.uniform(196.,247.) if light else rng.uniform(19.,76.)
            if kind=='pale':shade=rng.uniform(172.,209.)
            if kind=='stubble':shade=rng.uniform(110.,215.)
            angle=(.91 if upper[py,px] else .15)*np.sign(px-360)+rng.normal(0,.27)
            length=rng.uniform(2.,5.) if kind=='stubble' else rng.uniform(8.,18.)
            dx,dy=np.rint(length*np.array([np.sin(angle),np.cos(angle)])/2).astype(int)
            cv2.line(base,(px-dx,py-dy),(px+dx,py+dy),int(shade),1,cv2.LINE_AA)
    rgb=np.clip(base[:,:,None].astype('f')+[21.,-4.,-21.],0,255).astype('B')
    if scale!=1:
        rgb=cv2.resize(rgb,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
        q=(q+.5)*scale-.5
    return rgb,q,truth
