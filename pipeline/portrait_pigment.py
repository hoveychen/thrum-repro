"""Transfer local pigmentation from a casting photo without copying its lighting.

The neutral portrait remains the camera, shape and field reference. This optional
pass supplies colour detail only to complexion and reflectance. No generated map
or capture is overwritten. A missing mask, unreliable warp or occluded feature
contributes nothing.
"""
import json
import cv2
import numpy as np
from scipy.spatial import Delaunay, QhullError
from base import ramp
from banana import sha
from portrait_capture import use_pigment
from raster import read, raster, interp


def measurements(d, stem):
    info = json.loads((d/(stem+'.points.json')).read_text())
    if info.get('sha256') != sha(d/(stem+'.png')):
        raise ValueError(f'Stale {stem} landmarks')
    points = np.asarray(info['points'], dtype='f')
    if points.ndim != 2 or points.shape[0] != 478 or points.shape[1]<2 or not np.isfinite(points).all():
        raise ValueError(f'Invalid {stem} landmarks')
    return points[:,:2]


def span(p):
    return float(np.linalg.norm(p[473]-p[468]))


def features(p):
    # Dimensionless, relative to the measured cheek width. Use the eye
    # midpoint and not the crop, which varies with the hair silhouette.
    mid = (p[468]+p[473])/2.
    width = np.linalg.norm(p[454]-p[234])
    if width < 1:
        raise ValueError('Degenerate face width')
    return dict(pupilSpan=float(span(p)/width),
                eyeToChin=float(np.linalg.norm(p[152]-mid)/width),
                noseWidth=float(np.linalg.norm(p[327]-p[98])/width),
                mouthWidth=float(np.linalg.norm(p[291]-p[61])/width))


def skin(mask):
    return (mask[:,:,0] > 170) & (mask[:,:,1] < 85) & (mask[:,:,2] < 85)


def inside(mask, ipd):
    distance = cv2.distanceTransform(mask.astype('uint8'), cv2.DIST_L2, 5)
    return ramp(.036, .088, distance/ipd)


def warp(a, b, shape):
    """Return coordinates in the concept camera for each neutral face pixel."""
    # Use the convex hull of measured features only. A one-ring smoothing
    # on valid coordinates avoids highlights along triangle boundaries.
    h, w = shape
    tri = Delaunay(a[:468]).simplices
    t, bary, _ = raster(np.c_[a,np.ones(len(a))],tri,w,h)
    ok = t >= 0
    pos = np.zeros((h,w,2),dtype='f')
    pos[ok] = interp(b,tri,t[ok],bary[ok])
    den = cv2.GaussianBlur(ok.astype('f'),(0,0),3)
    pos = cv2.GaussianBlur(pos,(0,0),3)/np.maximum(.001,den[:,:,None])
    # Suppress folds, mismatched poses and anisotropic stretch, relative
    # to the global scale difference between the two cameras.
    scale = span(a)/span(b)
    x = cv2.Sobel(pos,cv2.CV_32F,1,0,scale=scale/8)
    y = cv2.Sobel(pos,cv2.CV_32F,0,1,scale=scale/8)
    determinant = x[:,:,0]*y[:,:,1] - x[:,:,1]*y[:,:,0]
    shear = np.hypot(x[:,:,0]-y[:,:,1],x[:,:,1]+y[:,:,0])
    trust = ramp(.32,.75,determinant)*ramp(1.95,1.3,determinant)*ramp(.68,.21,shear)
    trust = cv2.GaussianBlur(trust,(0,0),max(1.,.012*span(a)))
    return pos, inside(ok,span(a))*trust


def blur(a, sigma):
    return cv2.GaussianBlur(a,(0,0),max(.01,float(sigma)))


def combine(front, aligned, trust, ipd):
    """Keep broad luminance fixed. Carry supported hue and fine pigment."""
    def grey(rgb):
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    f = front.astype('f')
    c = aligned.astype('f')
    # Remove exposure differences over a ~3 mm radius. Compute the local
    # means with a normalized kernel so that hair can't bleed into the skin.
    sigma = .043*ipd
    support = blur(trust,sigma)
    def mean(a):
        return blur(a*trust[:,:,None],sigma)/np.maximum(.01,support[:,:,None])
    fc, cc = mean(f), mean(c)
    light = grey(cc)
    ratio = (grey(fc)+5)/(light+5)
    valid = trust*ramp(.28,.78,support)
    valid *= ramp(.48,.78,ratio)*ramp(1.88,1.25,ratio)
    valid *= ramp(20.,50.,light)*ramp(250.,225.,light)
    # Reject large edges (nostrils, eyelid margins, shadowed wisps) and
    # highlights. Fade the neighbourhood too, before sampling residuals.
    difference = np.maximum(abs(grey(f-fc)),abs(grey(c-cc)))
    invalid = ramp(21.,47.,difference)
    valid *= 1.-cv2.dilate(invalid,np.ones((9,9),'uint8'))
    valid = np.minimum(valid,blur(valid,.012*ipd))
    # Do not amplify the source's smallest variations. Keep some neutral
    # surface structure to avoid pushing this crop beyond its native detail.
    # Linear resampling already limits high frequencies. Smoothing again
    # erases freckles, especially when the source has fewer pixels.
    pigment = (c-cc)*np.clip(ratio,.84,1.15)[:,:,None]
    residual = f-fc
    amount = .89*valid
    update = amount[:,:,None]*np.clip(pigment-residual,-29.,29.)
    # Suppress gradual drift in tint and luminance near transitions.
    update -= amount[:,:,None]*blur(update,.068*ipd)/np.maximum(.18,blur(amount,.068*ipd)[:,:,None])
    # A broad blush can survive even when the neutral was lit differently.
    # Compare colour at matched local exposure. Preserve the exact grey
    # component and reject large hue disagreements and single dark marks.
    chroma=cc*np.clip(ratio,.84,1.15)[:,:,None]-fc
    chroma-=grey(chroma)[:,:,None]
    hue_trust=ramp(34.,14.,np.max(abs(chroma),axis=2))
    update+=chroma*(amount*hue_trust)[:,:,None]
    return np.clip(f+update,0.,255.),amount


def transfer(d, front=None):
    if front is None:
        front=read(d/'front.png')
    if not (d/'hairmask.png').is_file():
        return front.astype('f'),None,dict(state='no concept mask')
    a, b = measurements(d,'front'),measurements(d,'concept')
    report = dict(front=features(a),concept=features(b),ipd=[span(a),span(b)])
    if min(span(a),span(b)) < 100:
        return front.astype('f'),None,dict(report,state='insufficient sampling')
    for mask, img in (('hairmask','concept'),('mask','front')):
        path=d/(mask+'.json')
        if path.is_file():
            info=json.loads(path.read_text())
            saved=info.get('inputs',{}).get(img+'.png')
            if saved and saved!=sha(d/(img+'.png')):
                raise ValueError(f'{mask} references another {img}')
            if info.get('sha256') and info['sha256']!=sha(d/(mask+'.png')):
                raise ValueError(f'Stale {mask} receipt')
    fm = skin(read(d/'mask.png'))
    cm = skin(read(d/'hairmask.png'))
    concept = read(d/'concept.png')
    if fm.shape!=front.shape[:2] or cm.shape!=concept.shape[:2]:
        raise ValueError('Concept and neutral require aligned masks')
    try:
        xy, weight = warp(a,b,fm.shape)
    except QhullError:
        return front.astype('f'),None,dict(report,state='degenerate landmarks')
    aligned=cv2.remap(concept,xy,None,cv2.INTER_LINEAR)
    weight *= inside(fm,span(a))*cv2.remap(inside(cm,span(b)),xy,None,cv2.INTER_LINEAR)
    result,amount = combine(front,aligned,weight,span(a))
    ok = amount>.40
    report.update(state='applied',pixels=int(ok.sum()),fraction=float(ok.sum()/max(1,fm.sum())))
    if ok.sum() < .08*span(a)**2:
        return front.astype('f'),None,dict(report,state='insufficient support')
    def bands(rgb):
        lum=cv2.cvtColor(rgb.astype('f'),cv2.COLOR_RGB2GRAY)
        high=blur(lum,.0034*span(a))
        return [float(np.std(v[ok])) for v in (lum-high, high-blur(lum,.014*span(a)))]
    report['contrast']={k:bands(v) for k,v in [('neutral',front),('alignedConcept',aligned),('transfer',result)]}
    return result,amount,report


def colour(fit):
    if not use_pigment(fit.cfg):
        return read(fit.d/'front.png')
    if not hasattr(fit,'pigment_image'):
        pixels,_,report=transfer(fit.d)
        fit.pigment_image=np.rint(pixels).astype('uint8')
        fit.pigment_report=report
        (fit.cache/'pigment.json').write_text(json.dumps(report,indent=2)+'\n')
        print(fit.d.name,'portrait pigment',report['state'],report.get('pixels',0),flush=True)
    return fit.pigment_image
