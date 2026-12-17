"""Broad soft-tissue constraints outside the lip and eyelid boundaries."""
import numpy as np
from base import ramp
from character_fit import value
from observations import BROW

def pads(parent,pose,key):
    fit=parent.fit
    study=fit.studies[key]
    p0=fit.studies['neutral']['landmarks']
    delta=study['landmarks']-p0
    v=parent.v
    x,y,z=v.T
    result=pose.copy()
    front=ramp(-37.,-16.,z)
    smile=study['mouth']['width']/fit.studies['neutral']['mouth']['width']-1.
    amount=value(fit,'softTissue.cheekGain')
    for sign,inds,ids,outer,inner in [(-1,BROW[:5],[50,101,118,123,205],33,133),
                                       (1,BROW[5:],[280,330,347,352,425],263,362)]:
        u=x*sign
        side=ramp(-3.,6.,u)
        # Fit the named brow landmarks as a strip with a broad attachment
        # through the orbit. A few isolated lifted points pinch the eyelid.
        q=np.argsort(p0[inds,0]*sign)
        pos=p0[inds,0][q]*sign
        rest=np.interp(u,pos,p0[inds,1][q])
        lift=np.interp(u,pos,delta[inds,1][q])
        rx=np.interp(u,pos,delta[inds,0][q])
        tension=np.clip(np.mean(delta[inds,1]),-5.,6.)
        rim=ramp(1.7,9.,y)*ramp(54.,44.,u)*ramp(50.,31.,y)*side*front
        band=np.exp(-((y-rest)/13.4)**2)*rim
        aim=lift*(.52+.48*np.exp(-((y-rest)/22.)**2))
        result[:,1]+=band*np.clip(aim-(pose[:,1]-v[:,1]),-3.85,3.85)*.82
        result[:,0]+=.56*band*np.clip(rx-(pose[:,0]-v[:,0]),-2.,2.)
        release=ramp(.21,4.2,tension)
        if release:
            bridge=np.exp(-((u-8.5)/13.5)**2-((y-14.4)/14.8)**2)*rim
            result[:,0]+=.87*sign*bridge*release
            result[:,2]-=1.36*bridge*release
            result[:,1]+=.76*bridge*release
        # The cheek fills the triangular space below the outer canthus
        # and beside the alar wing. Match lift and forward movement from
        # front and oblique landmarks with a wide, smooth falloff.
        center=32.+.14*(abs(p0[outer,0])-44.)
        base=np.exp(-((u-center)/17.4)**2-((y+27.)/17.5)**2)
        malar=base*front*ramp(-5.3,-17.,y)*side*ramp(-55.,-38.,y)
        travel=np.median(delta[ids,1])
        squeeze=np.clip((delta[outer,1]+delta[inner,1])*.5,-1.,2.)
        action=np.clip(.54*ramp(.002,.25,smile)+.46*ramp(.28,4.3,travel),0.,1.)
        projection=.72*action
        if 'obliqueDelta' in study:
            depth=(.682*delta[ids,0]-study['obliqueDelta'][ids,0])/.731
            projection+=.34*np.clip(np.median(depth),-.76,3.95)
        pad=amount*action*malar
        result[:,1]+=pad*np.clip((.87*travel+.24*squeeze)-(pose[:,1]-v[:,1]),-2.09,2.4)*.68
        result[:,2]+=pad*np.clip(1.64+projection-.5*(pose[:,2]-v[:,2]),-.3,3.2)
        result[:,0]+=.75*sign*pad
        # The lateral canthus receives a smaller portion of the pressure.
        knit=amount*action*np.exp(-((u-46.)/9.3)**2-((y+8.)/9.1)**2)*front
        result[:,1]+=.75*knit
        result[:,2]+=.88*knit
    return result

