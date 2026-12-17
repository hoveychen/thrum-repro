"""Measure cast-shadow banding outside projected ear silhouettes in model millimetres."""
import cv2
import numpy as np


def probe(mask,rel,distance,facing,height,pitch):
    """Exclude the ear, the attached lobe, the outline and any background."""
    ear=np.zeros_like(mask,dtype='uint8')
    ear[mask]=distance<1.
    clearance=cv2.distanceTransform(1-ear,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)/pitch
    _,y,z=rel.T
    valid=np.zeros_like(mask)
    valid[mask]=(facing>.35)&(distance>3.)&(abs(y)<height*.83)&(z<height*.12)&(z>-height*.76)
    edge=cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)/pitch
    return valid&(clearance>2.65)&(clearance<22.)&(edge>2.8)


def measure(lit,clear,region,pitch):
    """Compare two frames whose only change is the key's shadow strength.

    Work on the change in displayed luma. The frequency band between
    0.30 and 1.04 mm isolates abrupt transitions within the shadow. Check
    shadow energy separately so turning off all shadows fails the test.
    """
    if region.sum()<pitch*pitch*15:raise ValueError('Insufficient skin behind the ear')
    delta=(clear.astype('f')-lit.astype('f'))@np.array([.2126,.7152,.0722],dtype='f')
    def blur(a,w):return cv2.GaussianBlur(a,(0,0),pitch*w)
    smooth=blur(delta,.30)
    high=np.abs(smooth-blur(delta,1.04))
    residue=np.abs(delta-smooth)
    edge=blur(high,.45)
    weights=region.astype('f')
    band=blur(high*weights,.66)/np.maximum(.64,blur(weights,.66))
    band[~region]=0
    row,column=np.unravel_index(band.argmax(),band.shape)
    return dict(band99=round(float(np.quantile(edge[region],.99)),4),
                peak=round(float(band[row,column]),4),pixel=[int(column),int(row)],
                p95=round(float(np.quantile(smooth[region],.95)),4),
                noise95=round(float(np.quantile(residue[region],.95)),4),
                areaMm2=round(float(region.sum()/pitch**2),2))

