"""Reproject the curved nape, throat and occiput from the calibrated cameras.

The head and neck have different UV charts. Evaluate both at the same physical
point to avoid blending either side to a flat color along the material boundary.
"""
from skincam import *
from neck_plate import Collar,ordinate

def diffuse(path,anchor,tone,s=40,contrast=1.):
    a=read(path).astype('f')
    u,v=anchor
    x,y=int(a.shape[1]*u),int(a.shape[0]*v)
    ref=np.median(a[y-40:y+40,x-60:x+60],(0,1))
    a*=np.minimum(2.,tone/ref)
    g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    low=blur(g,s)
    gain=np.clip((np.dot(tone,[.299,.587,.114])/np.maximum(low,12))**.61,.78,1.24)
    a*=gain[:,:,None]
    a+=np.clip(g-blur(g,3.8),-12,12)[:,:,None]*(contrast-1)
    return a.clip(0,255).astype('B')

def rear_masks(face,vi):
    """Interpolate contact, ear and lobe masks on the subdivided cage."""
    f,ft,tag=islands()
    ids,_,f,_=subset(f,ft,tag==0)
    weights=np.zeros((len(ids),3),'f')
    pocket=np.array([.3,.63,1,1,1,1,.97,.78,.28])
    for row,values in [(EAR_ROOT,(.68,.94,.06)),(EAR_BACK,(1,.47,.12)),
                       (EAR_RIM,(1,.072,.44)),(EAR_EDGE,(.535,.018,.84))]:
        for ix in [row,mirror()[row]]:
            row_ix=np.searchsorted(ids,ix)
            weights[row_ix]=np.array(values)[None,:]
            weights[row_ix,1]*=pocket
    M,_=catmull(len(ids),f)
    if M.shape[0]!=len(face.v):raise ValueError('Surface capture requires LOD0')
    return (M@weights)[vi].astype('f')

def support_window(fit,key):
    """Measure safe camera bounds for surface patches outside the face.

    Project the canonical ear attachment and fitted chin. Intersect the
    visible neck strip with the lower edge of the segmented portrait. A
    cropped shirt or varying guide scale must not set the neck pigment.
    """
    from conform import EAR_ROOT,EAR_EDGE,mirror
    folder=fit.d/'scan'
    path=folder/(key+'-mask.png')
    valid=silhouette(read(folder/(key+'.png')),read(path) if path.exists() else None)
    height,width=valid.shape
    cam=camera_matrix(fit,ANGLES[key],width)
    roots=np.array(EAR_ROOT)
    edge=np.array(EAR_EDGE)
    if key=='east':roots,edge=mirror()[roots],mirror()[edge]
    query=lambda p:(project(np.asarray(p),cam,width)[:,:2]+.5)/[width,height]
    foot=query(fit.v[roots])
    contour=query(fit.v[edge])
    if fit.identity:
        chin=-fit.studies['neutral']['landmarks'][152,1]*.01
    else:
        chin=float(np.clip(fit.eye_y-fit.v[474,1]+.37,.82,1.31))
    top=(np.min(np.nonzero(valid)[0])+.5)/height
    scale=cam[2]/width
    mid=np.median(foot[:,0]) if key in ('west','east') else .5
    x=np.arange(width)/width
    below=abs(x-mid)<min(.135,.304*scale)
    edge_y=np.where(valid,np.arange(height)[:,None],0).max(0)/height
    ys=edge_y[below]
    bottom=np.percentile(ys[ys>top],12) if np.any(ys>top) else top
    def y(h):
        return float(query([[0,fit.eye_y-h,fit.eye_z]])[0,1])
    start=y(chin)+.036*scale if key=='face' else max(y(.49),foot[:,1].max()+.106*scale)
    stop=bottom-.044*scale
    # A portrait cropped at the jaw has no trustworthy neck pixels.
    # In that case carry only the measured skin tone through the join.
    missing=stop-start<.1*scale
    if missing:start,stop=top+.18*(bottom-top),top+.35*(bottom-top)
    focus=.5*(start+stop)
    return dict(top=float(top),bottom=float(bottom),scale=float(scale),chin=float(chin),
                focus=float(focus),span=float(.5*(stop-start)),mid=float(mid),
                root=np.median(foot,0).tolist(),tip=np.median(contour,0).tolist(),
                origin=y(0.),missing=bool(missing))


class Boundary:
    def __init__(self,fit,tone):
        from conform import EAR_ROOT
        self.fit=fit
        self.tone=tone
        src=fit.d/'scan'
        self.windows={key:support_window(fit,key) for key in ('face','west','east','back')}
        (fit.cache/'skin-windows.json').write_text(json.dumps(self.windows,indent=2))
        self.attachment=np.clip(np.median(fit.v[EAR_ROOT,0])-.607,-.056,.065)
        def plate(key,gain,contrast):
            zone=self.windows[key]
            if zone['missing']:
                return np.broadcast_to(np.uint8(np.clip(tone*gain,0,255)),(2048,2048,3)).copy()
            return diffuse(src/(key+'.png'),(zone['mid'],zone['focus']),tone*gain,contrast=contrast)
        self.front=plate('face',[.91,.889,.865],1.17)
        self.west=plate('west',[.941,.92,.897],1.28)
        self.east=plate('east',[.941,.92,.897],1.28)
        self.back=plate('back',[.924,.921,.897],1.21)
        self.collar=Collar()
        # Only the unregistered fallback uses these stripped plates.
        # Keep the independent ear and skull observations intact.
        take=self.collar.plate
        nape=take(self.back,self.windows['back'],tone*[.924,.921,.897],True,key='back')
        self.plates=(take(self.west,self.windows['west'],tone*[.941,.92,.897],key='west'),
                     take(self.east,self.windows['east'],tone*[.941,.92,.897],key='east'),
                     take(self.front,self.windows['face'],tone*[.91,.889,.865],key='face'),nape)
        rear_luma=cv2.cvtColor(self.back,cv2.COLOR_RGB2GRAY).astype('f')
        self.grain=np.clip(rear_luma-blur(rear_luma,3.8),-11,11)
        rear=self.windows['back']
        anchor=(.5,rear['origin']-.37*rear['scale'])
        self.rear=diffuse(src/'back.png',anchor,tone*[.91,.933,.93],s=102,contrast=1.24)
        self.ear=.39*np.array(rear['root'])+.61*np.array(rear['tip'])
        ear=diffuse(src/'back.png',tuple(self.ear),tone,s=28,contrast=1.05).astype('f')
        # Only the small skin detail is portable across folds. A low
        # frequency red shadow from the source would slide up the skull
        # as the two ears differ in height and flare.
        relief=np.clip(ear-blur(ear,6),-10,10)
        self.pinna=(tone*[.956,.912,.896]+relief*.97).clip(0,255).astype('B')
        self.crown=fit.v[np.unique(islands()[0][islands()[2]==0]),1].max()-fit.eye_y
    def call(self,p,n,neck,attachment=None):
        x,y,z=p.T
        h=self.fit.eye_y-y
        rad=np.arctan2(x,z-.32)
        angle=abs(rad)
        # Match a ring of the surface at a time. Avoid ears, the chin and
        # shirt in each camera by using only the visible wedge of the neck.
        def photo(img,u,v):
            return sample(img,np.c_[u,v]*2048-.5).astype('f')
        # Avoid clamping the source coordinates to a line. That smears a
        # row of beard hairs across the whole throat when the jaw opens.
        def side_patch(key,image):
            chart=self.windows[key]
            v=ordinate(chart,key,h-.966)
            sign=1 if key=='west' else -1
            u=chart['mid']-sign*chart['scale']*(.245*np.cos(angle)-.05*ramp(.935,.626,h))
            return photo(image,u,v)
        west,east,portrait_image,nape=self.plates
        side=np.where((x>0)[:,None],side_patch('west',west),side_patch('east',east))
        posterior=self.windows['back']
        back_y=ordinate(posterior,'back',h-.957)
        back=photo(nape,.5-.447*posterior['scale']*np.sin(rad),back_y)
        portrait=self.windows['face']
        fy=ordinate(portrait,'face',h-portrait['chin']-.076)
        front=photo(portrait_image,.5+.483*portrait['scale']*np.sin(rad),fy)
        rear=ramp(1.71,2.50,angle)
        ahead=ramp(1.095,.32,angle)*ramp(.785,.97,h)
        color=side+(back-side)*rear[:,None]
        color+=(front-color)*ahead[:,None]
        color=self.collar.colour(color,p,n)
        if neck:return color,np.ones(len(p))
        # A mostly orthographic posterior view works better than optical
        # flow in dense stubble. Use the actual upper skull and taper into
        # measured nape color, well away from the head/neck junction.
        top=posterior['top']+.018*posterior['scale']
        t=(self.crown+h)/(self.crown+.5)
        vv=top+(posterior['origin']+.5*posterior['scale']-top)*t
        uu=.5-.895*posterior['scale']*x
        cap=photo(self.rear,uu,vv)
        clean=ramp(.72,.49,abs(x))*ramp(.244,-.137,z)
        clean*=ramp(.97,.752,-h/self.crown)*ramp(.504,.305,h)
        clean*=ramp(.0,-.7,n[:,2])
        band=ramp(.485,.797,h)*ramp(.925,.523,z)
        band=np.maximum(band,ramp(.81,1.153,h)*ramp(1.27,.926,z))
        band=np.maximum(band,ramp(.12,.515,h)*ramp(.172,-.075,z))
        band*=ramp(.711,.554,abs(x))
        # Extend the rear plate to where the posterior neck becomes visible.
        total=clean+band*(1-clean)
        avg=(clean/np.maximum(total,.0001))[:,None]
        result=color+(cap-color)*avg
        # The rear-facing side of the pinna is frequently hidden by the
        # helix in side projections. Sample only the corresponding ear in
        # the posterior camera. Blend into the area behind the earlobe.
        ax=abs(x)
        delta=self.attachment
        auricle=ramp(.52+delta,.625+delta,ax)*ramp(.54,.365,z)*ramp(.017,.177,z)
        auricle*=ramp(-.165,-.03,h)*ramp(.601,.441,h)
        auricle*=np.maximum(ramp(.05,-.535,n[:,2]),ramp(.345,.225,z)*ramp(.82,.624,ax))
        # Reproject the rear cartilage locally into its measured support.
        u=self.ear[0]+.021*np.tanh((.678+delta-ax)/.067+(z-.32)*1.6)
        v=self.ear[1]+.069*np.tanh((h-.154)/.178)
        patch=photo(self.pinna,np.where(x>0,u,1-u),v)
        # At the superior root, carry short shaved hairs over the temple
        # until the ridge actually turns behind the ear. Source the grain
        # from above the ear to avoid projecting a second ear here.
        root=ramp(.198+delta,-.01+delta,h)*ramp(.736+delta,.631+delta,ax)
        ridge=ramp(.379,.256,z)*ramp(-.015,.169,z)*ramp(-.217,-.082,h)
        ridge*=ramp(.231,.078,h)*ramp(.783+delta,.677+delta,ax)
        auricle=np.maximum(auricle,ridge*ramp(.478,.609,ax))
        stubble=photo(self.rear,.5-np.sign(x)*(.119-.30*(z-.25)),.30+.32*h)
        ear,contact,helix=attachment.T
        tissue=ramp(.079,.54,ear)
        # A camera behind the ear sees the convex side wall and projects
        # its shadow onto the temporal bone too. Replace both its pigment
        # and residual normal with the adjacent continuous scalp field.
        skull=ramp(.34,.511,ax)*ramp(-.02,.148,z)*ramp(-.172,.026,h)*ramp(.725,.532,h)
        gutter=ramp(.479+.45*(h-.2),.315+.47*(h-.2),z)
        skull*=np.maximum(gutter*ramp(.28,-.022,n[:,2]),ramp(.027,-.26,n[:,2])*ramp(.66,.572,z))
        skull*=ramp(.743+delta,.652+delta,ax)
        auricle=np.maximum(np.maximum(auricle,ramp(.037,.526,ear)),skull)
        # Use a local tangent chart behind the lobe. Reusing the cylindrical
        # neck chart at this angle stretches a single column of pores.
        layer=photo(self.back,.5-np.sign(x)*(.265*(z-.33)+.188*(ax-.61)),.72+.145*(h-.303))
        layer=layer*.64+.36*self.tone*[.95,.917,.895]
        layer+=(stubble-layer)*root[:,None]
        patch=layer+(patch-layer)*tissue[:,None]
        patch*=1+helix[:,None]*[.061,.014,.025]-contact[:,None]*[.273,.426,.407]
        texture=photo(self.grain,.5-.337*(z-.36)+.18*(ax-.57),.715+.228*(h-.216))
        patch+=(texture*(1-.89*root))[:,None]*.63
        t=total*(1-auricle)+auricle
        final=result+(patch-result)*(auricle/np.maximum(.00001,t))[:,None]
        return final,t

def native_support(fit,p,n,attachment):
    """Where the colour of the 3D scan is useful without a camera warp.

    The same smooth functions of model position run on both UV charts. Avoid
    painted eyes, lips and ear doubles. Preserve the calibrated scar and brows.
    """
    x,y,z=p.T
    h=fit.eye_y-y
    ax=abs(x)
    from follicles import support
    fibres=support(fit)
    jaw=ramp(.22,.432,ax)*ramp(.251,.538,h)*ramp(1.16,.85,h)*ramp(.555,.853,z)
    jaw*=ramp(.48,.084,abs(n[:,1]))*.33+.67
    chin=ramp(.83,.993,h)*ramp(1.37,1.08,h)*ramp(.96,1.32,z)
    scalp=ramp(1.04,.486,z)*ramp(.139,-.159,h)
    posterior=ramp(.353,.108,z)*ramp(.745,.293,h)
    upper=ramp(.589,.735,ax)*ramp(.69,.45,z)*ramp(-.18,.007,h)*ramp(.575,.398,h)
    # A neck band is evaluated in the same frame up to the material boundary.
    throat=ramp(.45,.674,h)*ramp(1.39,.997,z)
    throat=np.maximum(throat,ramp(1.052,1.287,h)*ramp(1.763,1.424,h))
    throat*=ramp(1.72,1.38,h)
    blend=np.maximum(.71*throat,.69*posterior)
    blend=np.maximum(blend,scalp*(.29+.22*fibres))
    blend=np.maximum(blend,(.213+.64*fibres)*np.maximum(jaw,chin*.89))
    # Preserve the helix, antihelix and tragus registered to the side views.
    blend*=1.-upper*ramp(-.33,.17,n[:,2])
    if attachment is not None:
        ear,contact,helix=attachment.T
        blend=np.maximum(blend,.63*ramp(.28,.91,ear)*ramp(-.21,-.74,n[:,2]))
        blend*=1.-.56*contact
    return blend

def gather(fit,sizes=(3072,1536)):
    from jaw_visibility import neutral
    jaw=neutral(fit)
    src=fit.d/'scan'
    frontal=cv2.resize(read(src/'frontal/base.jpg'),(512,512))
    tone=np.median(np.concatenate([frontal[y-12:y+13,x-13:x+14].reshape(-1,3)
            for x,y in [(309,295),(205,293),(219,214),(277,205),(173,285),(337,285),(255,185),(301,182)]]),0)
    boundary=Boundary(fit,tone)
    for mesh,n,key in zip(prep(fit),sizes,['','-neck']):
        pos,uv,normals,t,signs,f,vi=mesh.frame()
        ear_weights=None if key else rear_masks(mesh,vi)
        pos,normals=map(lambda a:a.astype('f'),(pos,normals))
        q,b,_=raster(np.c_[uv*[n,-n]+[-.5,n-.5],np.ones(len(uv))],f,n)
        cfg=read(src/('confidence'+key+'.png'))
        out=np.zeros((n,n,4),'B')
        support=np.zeros((n,n),'B')
        for start in range(0,n,80):
            r=slice(start,start+80)
            ok=q[r]>=0
            hit=q[r][ok]
            if not len(hit):continue
            bar=b[r][ok]
            p=interp(pos,f,hit,bar)
            norm=unit(interp(normals,f,hit,bar))
            attachment=None if key else interp(ear_weights,f,hit,bar)
            support[r][ok]=255*native_support(fit,p,norm,attachment)
            color,alpha=boundary.call(p,norm,bool(key),attachment)
            # Make the contact edge identical on both charts (full opacity).
            if not key:
                alpha=np.maximum(alpha,ramp(197,6,cfg[r][ok][:,0].astype('f')))
                # At grazing angles a padded angular camera is not an
                # observation. Use the curved, common skin field when
                # neither the frontal nor any side view supports a pixel.
                if jaw.distance is not None:
                    mm=(p-[0.,fit.eye_y,fit.eye_z])*100.
                    lost=1.-jaw.transfer(mm,norm)
                    below=ramp(jaw.top,jaw.centre,mm[:,1])
                    under=ramp(.10,-.57,norm[:,1])*below
                    confidence=cfg[r][ok][:,1].astype('f')/255.
                    unseen=lost*ramp(.82,.31,confidence)
                    alpha=np.maximum(alpha,under*unseen)
                    # Oblique projections also stretch the jaw contour
                    # as they go out of view. If a ray from the native
                    # 3-D scan reaches the same skin, it has real area
                    # here. Its own visibility and clothing tests remain
                    # in native_mix. Release the extra weight before the seam.
                    # Hand colour over on a broader footprint than fine
                    # relief. Abruptly changing white balance at the last
                    # few pixels of a projection draws a ring in motion.
                    trusted=under*(1.-jaw.support(mm,5.3))*cfg[r][ok][:,0].astype('f')/255.
                    support[r][ok]=np.maximum(support[r][ok],255.*trusted).astype('B')
            out[r][ok]=np.c_[color,alpha*255].clip(0,255).astype('B')
        Image.fromarray(support).save(src/('native'+key+'.png'),compress_level=2)
        Image.fromarray(out).save(src/('boundary'+key+'.png'),compress_level=2)
        print(fit.d.name,'continuous',mesh.name,flush=True)
if __name__=='__main__':
    for c in sys.argv[1:]:gather(conform(c))
