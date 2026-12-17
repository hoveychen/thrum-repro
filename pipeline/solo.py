"""Calibrate isolated oral action units against the fitted pose library.

Captured combinations constrain the sum of several controls. Their single
axes are underdetermined. Keep the two sides separable, use the fitted lip
return as a shared local frame and constrain the individual motions *before*
solving the residuals for posed combinations.
"""
import numpy as np
from base import ramp

def distribute(v,d,measured):
    from lip_rings import BOOTH
    x,y,z=(v-v[474]).T
    X=abs(x)
    front=ramp(-49,-29,z)
    field=front*ramp(49,31,X)*ramp(-36,-21,y)*ramp(25,13,y)
    corner=ramp(5,22,X)*ramp(44,30,X)
    sides=np.sign(x)
    target=lambda key:measured[key]-v
    # Subtract the opening of the jaw from the isolated rounding motion.
    # A unilateral smile is half the curved observed opening in the centre
    # and preserves the whole corner excursion on its own side.
    smile=.24*target('closedSmile')+.36*target('gentle')+.40*target('full')
    funnel=.49*target('U')+.37*target('O')+.14*target('pucker')
    funnel[:,1]+=2.14*ramp(15.,-4.,y)
    close=target('M').copy()
    close[:,1]-=.17*y*ramp(19,5,abs(y))
    pout=target('pucker').copy()
    pressure=target('M')*.83+close*.32
    # An unopposed close acts on the lip rolls and muscle, never with
    # the full travel of an already opened mandible.
    d['mouthClose'][:]=field[:,None]*close
    for side,sign in [('Left',1),('Right',-1)]:
        weight=ramp(-13.,13.,x*sign)
        for act,basis in [('Smile',smile),('Press',pressure)]:
            k='mouth'+act+side
            change=weight[:,None]*basis
            if act=='Press':
                influence=front*ramp(55.,30.,X)*ramp(41.,19.,abs(y))
                d[k]*=1.-.86*influence[:,None]
                d[k]+=influence[:,None]*change
            else:
                d[k]+=(change-d[k])*field[:,None]
        # Raise the upper roll over the incisor while leaving the lower
        # lip gently supported. Use the registration from the F study,
        # which reveals the edge without a large jaw excursion.
        high=ramp(-2.7,1.1,y)
        high[BOOTH[0][1:8]]=high[BOOTH[1][1:8]]=ramp(16,9,np.arange(20))
        k='mouthUpperUp'+side
        basis=target('F')*high[:,None]
        basis[:,1]+=.87*high*ramp(28,16,X)
        d[k]+=(basis*weight[:,None]-d[k])*field[:,None]
        # Isolate the pull of the depressor from the mandible in the
        # articulated E study. Translate neighbouring rows together so the
        # dry surface cannot turn through the lower wet margin.
        lower=ramp(1.43,-3.18,y)
        lip=ramp(-27.,-8.,y)*ramp(33.,14.,X)
        for ix in BOOTH:
            lower[ix[:9]]=ramp(10.98,14.4,np.arange(20))
        extent=np.clip(-target('E')[493,1]+.17*target('jaw')[493,1],4.6,6.85)
        pad=target('E')-.19*target('jaw')
        basis=np.c_[.79*np.tanh(pad[:,0]/2.4),
                    -extent+.68*np.tanh((pad[:,1]+extent)*.45),
                    1.53+.71*np.tanh(pad[:,2]/2.85)]
        basis*=((.09+.91*lower)*lip*weight)[:,None]
        k='mouthLowerDown'+side
        d[k]+=(basis-d[k])*field[:,None]
        # Lateral excursion pivots over the canine eminence.
        tx=sign*(6.4-2.85*corner)
        turn=np.c_[tx,.97*corner*sign*sides,-.16*tx*x/4.5+1.6]
        d['mouth'+side]+=(turn-d['mouth'+side])*field[:,None]
    for k,basis in [('mouthPucker',pout),('mouthFunnel',funnel)]:
        d[k]+=(basis-d[k])*field[:,None]

    # The wet edge translates as one strip for a closed-mouth action. Fit
    # a shared vector field on the actual curved rest margins, so pressure,
    # rolling and lateral pulls cannot draw one margin through the other.
    upper=np.r_[BOOTH[0][2,12:0:-1],BOOTH[1][2,0:13]]
    lower=np.r_[BOOTH[0][2,12:19],BOOTH[1][2,19:11:-1]]
    ii=np.r_[upper,lower]
    sel=np.asarray(BOOTH)
    wet=np.unique(sel[:,:9])
    r=np.zeros(len(v))
    sign=np.zeros(len(v))
    for ix in BOOTH:
        r[ix]=np.arange(len(ix))[:,None]
        sign[ix]=np.sign(12.-np.arange(20))
    dist=(x[wet,None]-x[ii])**2
    W=np.exp(-dist/(2*3.93**2))
    W/=W.sum(1,keepdims=True)
    near=ramp(8.7,2.1,r[wet])
    roll=ramp(7.2,2.,r[wet])
    for key,move in d.items():
        if not (key.startswith('mouth') or key=='cheekPuff' or key.startswith('noseSneer')):continue
        if key.startswith(('mouthSmile','mouthLowerDown','mouthUpperUp','mouthFunnel','mouthShrugUpper')):continue
        pull=W@move[ii]
        if key.startswith('mouthRoll'):
            # Maintain the rotation relative to the contact curve.
            pull[:,1]*=.76
        intensity=ramp(.1,2.05,np.linalg.norm(pull,axis=1))
        safety=.125*(.27+.73*intensity)
        pull[:,1]+=sign[wet]*safety
        if key=='mouthClose':pull[:,1]*=.46
        move[wet]+=(pull-move[wet])*np.stack([near,roll,near],1)
