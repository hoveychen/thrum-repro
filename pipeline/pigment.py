from register import *

class Pigment:
    def __init__(self,fit):
        self.fit=fit
        self.short=fit.cfg['style']=='swept'
        self.sides=side_projections(fit)
        self.face_only=fit.cfg.get('faceOnly',False)
        if self.face_only:return
        self.photo=read(fit.d/'concept.png')
        self.origin,self.scale=camera_info(fit)
        mask=read(fit.d/'hairmask.png')
        hair=(mask[:,:,0]>128)&(mask[:,:,2]>128)
        self.hair=cv2.GaussianBlur(hair.astype('f'),(0,0),6)
        self.fringe=cv2.GaussianBlur(hair.astype('f'),(0,0),31)
        self.nape=read(fit.d/'front.png')
    def albedo(self,posw,nw,front,mid,around,tone,ratio,roots=True):
        X,Y,Z=posw.T
        x=abs(X);y=Y-self.fit.eye_y
        lateral=posw[:,[2,1]]*[702,-702]+[580,820+self.fit.eye_y*702]
        side=np.where((X>0)[:,None],sample(self.sides[0],lateral),sample(self.sides[1],lateral))
        side=np.where(((side[:,0]>60)&(side[:,0]-side[:,2]>13))[:,None],side*ratio,tone)
        side=side*.87+tone*.13
        sw=ramp(.19,.62,x)*ramp(-.20,.12,Z)*ramp(self.fit.eye_z+.10,self.fit.eye_z-.22,Z)
        around=around+(side-around)*sw[:,None]
        # Fade out before foreshortening stretches stubble over side-facing quads.
        front*=1-ramp(.43,.67,x)*ramp(1.48,.96,Z)
        front*=1-ramp(self.fit.eye_z-.34,self.fit.eye_z-.64,Z)
        color=mid*front[:,None]+around*(1-front[:,None])
        return self.scalp(posw,color,tone) if roots else color
    def scalp(self,pos,color,tone):
        if self.face_only:return color
        X,Y,Z=pos.T
        x=abs(X);y=Y-self.fit.eye_y
        cp=(pos[:,:2]-[0,self.fit.eye_y])*[self.scale,-self.scale]+self.origin
        hair=sample(self.hair,cp)
        fringe=sample(self.fringe,cp)
        cap=ramp(.75,.85,y)
        side=ramp(.47,.1,Z)*ramp(-.68,-.46,y)
        top=ramp(.17,.33,y)*ramp(.96,.43,Z)*ramp(.41,.6,x)
        cover=np.maximum(np.maximum(cap,side),top)
        base=np.array([86,76,68] if self.short else [32,20,16])
        # Blend the reference roots into a procedural underlayer. Leave ears clear.
        view=ramp(.34,.95,Z)*ramp(-.02,.21,y)
        if self.short:
            view=np.maximum(view,ramp(.46,.79,Z)*ramp(.47,.59,x)*ramp(-.28,-.06,y))
        h=np.maximum(hair,fringe*.90)*view
        ear=ramp(.64,.74,x)*ramp(.64,.51,Z)*ramp(.25,.05,y)
        h*=1-ear
        cover*=1-ear
        c=color*(1-cover[:,None])+base*cover[:,None]
        roots=sample(self.photo,cp).astype('f')*.79+base*.21
        c=c*(1-h[:,None])+roots*h[:,None]
        return c*(1-.14*fringe*view)[:,None]

def camera_info(fit):
    p=landmarks(fit.d,'concept')
    return p[[468,473]].mean(0),(p[473,0]-p[468,0])/(fit.cfg.get('pupilSpanMm',62.5)*.01)
