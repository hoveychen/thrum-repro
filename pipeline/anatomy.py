from conform import *
from mesh import Mesh,bone_weight

def face_shapes(fit):
    if fit.identity and hasattr(fit,'fitted_shapes'):return fit.fitted_shapes
    v=fit.v
    stack=shape_stack().copy()
    if fit.identity:
        from articulation import transfer
        stack=transfer(fit,stack)
    f,ft,tag=islands()
    W=neighbor(len(v),f)
    for orb,rad,lid in fit.eyes:
        side='Left' if orb[0]>0 else 'Right'
        # Adapt upper travel to the measured aperture. Both margins meet in one curve.
        delta=stack[:,FACS.index('eyeBlink'+side)]
        delta*=np.ptp(v[lid,1])/.117
        x=(v[lid,0]-orb[0])/rad[0]
        goal=v[lid].copy()
        goal[:,1]=orb[1]-.033+.022*x*x+.002*x*np.sign(orb[0])
        goal[:,2]=orb[2]+rad[2]*np.sqrt(np.maximum(.03,1-x*x-((goal[:,1]-orb[1])/rad[1])**2))+.012
        goal[:,1]+=np.where((np.arange(28)<=7)|(np.arange(28)>=22),-.003,.003)
        adjust=np.zeros_like(v)
        residual=goal-v[lid]-delta[lid]
        for _ in range(32):
            adjust=.94*(W@adjust)
            adjust[lid]=residual
        delta+=adjust
    # Add an inward pull to the medial brow and drive the fatty cheek pad upward.
    # The stock targets move the lips well but leave too little motion around the eye.
    for sign,side in [(1,'Left'),(-1,'Right')]:
        x,y,z=v.T
        x=x*sign;y=y-fit.eye_y
        visible=ramp(fit.eye_z-.4,fit.eye_z-.10,z)
        medial=np.exp(-((x-.16)/.14)**2-((y-.155)/.106)**2)*visible
        stack[:,FACS.index('browDown'+side)]+=medial[:,None]*[-.022*sign,-.015,.026]
        bag=np.exp(-((x-.396)/.217)**2-((y+.267)/.187)**2)*visible
        stack[:,FACS.index('cheekSquint'+side)]+=bag[:,None]*[.012*sign,.044,.035]
        stack[:,FACS.index('mouthSmile'+side)]+=bag[:,None]*[.009*sign,.028,.034]
        # Nose crease and lip elevators, with a much smaller secondary bulge on young skin.
        fold=np.exp(-((x-.21)/.091)**2-((y+.382)/.15)**2)*visible
        stack[:,FACS.index('noseSneer'+side)]+=fold[:,None]*[.012*sign,.028,.021]
        alar=np.exp(-((x-.142)/.103)**2-((y+.36)/.12)**2)*visible
        stack[:,FACS.index('noseSneer'+side)]+=alar[:,None]*[.009*sign,.048,-.008]
        # Smooth the line of action from the modiolus into the cheek pad.
        sy=v[:,1]-v[474,1]
        soft=ramp(.105,.257,x)*ramp(.455,.31,x)*np.exp(-((sy-.073)/.18)**2)*visible
        for key in ['mouthSmile','mouthDimple','mouthFrown']:
            diff=stack[:,FACS.index(key+side)]
            for _ in range(7):
                diff+=.76*soft[:,None]*((W@diff)-diff)
        # Keep a convex upper vermilion as the corners pull up.
        lip=np.exp(-((x-.097)/.14)**2-((sy-.065)/.048)**2)*visible
        stack[:,FACS.index('mouthSmile'+side)]+=lip[:,None]*[.001*sign,.014,.017]
        stack[:,FACS.index('mouthUpperUp'+side)]+=lip[:,None]*[0,.01,.012]
        tension=np.exp(-((x-.107)/.133)**2-((sy+.169)/.105)**2)*visible
        stack[:,FACS.index('mouthPress'+side)]+=tension[:,None]*[-.016*sign,.029,.026]
    # Let the lower lip follow the moving arch with a compliant border.
    # Limit the excess pull at maximum opening near the central incisors.
    x,y,z=(v-v[474]).T
    lower=stack[:,FACS.index('jawOpen')]
    weight=ramp(-.078,-.23,lower[:,1])*ramp(.40,.16,abs(x))*ramp(-.39,-.18,z)*ramp(-.45,-.089,y)
    lower[:,1]+=weight*(.051+.013*fit.cfg['age'])
    lower[:,2]+=weight*.017
    # The upper lip slides over the canine eminence as the mouth opens.
    # Keep a buffer on the inner lip wall even in combined stretched poses.
    upper=ramp(-.032,.008,y)*ramp(.156,.063,y)*ramp(.094,.145,abs(x))*ramp(.277,.205,abs(x))
    upper*=ramp(-.221,-.096,z)
    lower[:,2]+=.022*upper
    for sign,side in [(1,'Left'),(-1,'Right')]:
        stack[:,FACS.index('mouthSmile'+side),2]+=.008*upper*ramp(0,.084,sign*x)
    # Draw the corners inward as the lips round, distributing the motion
    # into the cheek instead of pinching the center of the oral aperture.
    corners=ramp(.067,.18,abs(x))*ramp(.374,.205,abs(x))*np.exp(-(y/.128)**2)*ramp(-.365,-.12,z)
    for channel,inset in [('mouthPucker',.021),('mouthFunnel',.017)]:
        delta=stack[:,FACS.index(channel)]
        delta[:,0]-=np.sign(x)*inset*corners
        delta[:,2]+=.018*corners
        delta[:,1]-=.007*corners
        influence=ramp(.022,.113,abs(x))*ramp(.38,.23,abs(x))*ramp(-.36,-.16,z)*np.exp(-(y/.11)**2)
        for _ in range(3):delta+=.52*influence[:,None]*((W@delta)-delta)
    # Fit the two true inner margins separately. The pucker and funnel
    # channels otherwise invert the order of the wet line during rounded
    # vowels. Diffuse the corrections into the lip body and surrounding pad.
    def propagate(upper,lower,kind,amount):
        fixed=np.zeros(len(v),bool)
        change=np.zeros_like(v)
        for sign,side in [(1,'Left'),(-1,'Right')]:
            delta=stack[:,FACS.index(kind+side)] if kind!='round' else None
            for ring,profile in [(UPPER,upper),(LOWER,lower)]:
                indices=np.asarray(ring) if sign>0 else mirror()[ring]
                fixed[indices]=True
                change[indices]=np.array(profile)*[sign*.01,.01,.01]
            if delta is not None:
                d=change.copy()
                for _ in range(18):
                    d=np.where(fixed[:,None],change,.926*(W@d))
                d*=ramp(-.07,.07,sign*x)[:,None]
                delta+=amount*d
                fixed[:]=False
                change[:]=0
        if kind=='round':
            d=change.copy()
            for _ in range(16):d=np.where(fixed[:,None],change,.921*(W@d))
            for k in ('mouthFunnel','mouthPucker'):stack[:,FACS.index(k)]+=amount*d
    def vertical(row):return [[0,k,0] for k in row]
    propagate(vertical([0,.09,.43,.98,1.81,2.1,1.97,1.61,1.31,1.03,.82,.39,0]),
              vertical([0,-.28,-1.23,-1.34,-.99,-.61,-.31,0]),'round',.638)
    # Roll the cheek attachment under the upper lip. A younger, broad
    # expression exposes more upper gum and less of the rear buccal corridor.
    young=1-fit.cfg['age']
    roll=.32+young*.88
    hi=[0,.03,.13,.22,.46,.74,.96,1.25,1.11,.63,.36,-.22,-1.1]
    hi=np.array(hi)+np.array([.89,.89,.79,.74,.67,.47,.3,.06,0,0,0,0,0])*young
    lo=[-.04,-.11,-.52,-1.27,-1.92,-2.14,-1.77,-1.1]
    def roll_lip(vals,ts):
        return [[-roll*2.39*t**2,y,.21+1.87*t**2] for y,t in zip(vals,ts)]
    propagate(roll_lip(hi,[0,.12,.25,.37,.49,.59,.69,.79,.86,.92,.966,.987,1]),
              roll_lip(lo,[0,.26,.49,.711,.864,.95,.99,1]),'mouthSmile',1)
    # The lower lip peels away from the canines as the depressors fire.
    # Fit the margin on its own curve, then carry the effect through the
    # vermilion and chin. Sharing the mouth corner preserves the seal.
    draw=[1.59,2.44,4.35,5.24,3.96,2.05,.86,0.]
    propagate(vertical(np.zeros(len(UPPER))),[[0,-h,.34*h] for h in draw],
              'mouthLowerDown',.87+.28*young)
    # Keep the pull of the corners from exposing an excessive triangular
    # strip of gum over the canines. The two sides can still move alone.
    for sign,side in [(1,'Left'),(-1,'Right')]:
        wing=ramp(.048,.206,sign*x)*ramp(.358,.219,sign*x)
        wing*=np.exp(-((y-.008)/.111)**2)*ramp(-.26,-.136,z)
        stack[:,FACS.index('mouthSmile'+side)]+=wing[:,None]*[.0028*sign,-.0205,.009]
    # Keep the inner lip wall ahead of the incisor and canine plane. The
    # trailing corner travels forward as it slides across a curved arch.
    # The canonical roll travels almost 10 mm inside the mouth. The rest
    # depth varies with both the fit and the chosen incisor setback.
    wall=ramp(-.316,-.165,z)*ramp(-.177,-.038,y)*ramp(.181,.06,y)
    setback=fit.cfg.get('dentition',{}).get('recess',8.55)
    for sign,side in [(1,'Left'),(-1,'Right')]:
        under=np.exp(-((x*sign+.208)/.121)**2)*wall
        move=stack[:,FACS.index('mouth'+side)]
        move[:,2]+=under*(.037-.004*(setback-8.))
    roll=stack[:,FACS.index('mouthRollUpper')]
    roll[:,2]*=1-wall*(.61+.043*(8.-setback))
    roll[:,1]*=1-.29*wall
    # Roll the lower vermilion out very slightly to cushion a protruding tip.
    # The tongue itself carries the bulk of the corresponding displacement.
    cushion=np.exp(-(x/.122)**2-((y+.054)/.052)**2)*ramp(-.14,-.024,z)
    stack[:,FACS.index('tongueOut')]+=cushion[:,None]*[0,-.0048,.0071]
    for sign,side in [(1,'Left'),(-1,'Right')]:
        fold=ramp(-.245,.04,z)*np.exp(-((x*sign-.303)/.126)**2-((y-.086)/.142)**2)
        stack[:,FACS.index('mouthSmile'+side)]+=fold[:,None]*[-.0078*sign,.0058,.024]
    shapes={k:stack[:,i,:] for i,k in enumerate(FACS)}
    if fit.identity:
        from articulation import fit_motion
        before=fit.v.copy()
        fit.fitted_shapes=fit_motion(fit,shapes)
        fit.fitted_offset=fit.v-before
        return fit.fitted_shapes
    return shapes

def lid_motion(mesh,inner,center,rad,side,W,lod):
    """Move the entire thickness of the lid along the eyeball.

    Moving one loop to the desired seam lets the next loop roll over it.
    Derive a continuous displacement from both sides of the actual aperture.
    The wet inner edges close first. The lash roots stay slightly apart.
    """
    from scipy.sparse.csgraph import dijkstra
    layer=dijkstra(W,directed=False,unweighted=True,indices=inner,min_only=True,limit=35)
    if lod:layer*=2
    ii=np.flatnonzero(layer<34)
    k=layer[ii]
    x,y,z=(mesh.v[ii]-center).T
    edge=k<5.9
    spread=abs(x[:,None]-x[edge][None,:])
    hi=np.max(y[edge][None,:]-.64*spread,axis=1)
    lo=np.min(y[edge][None,:]+.64*spread,axis=1)
    pivot=.5*(hi+lo)
    half=np.maximum(.011,(hi-lo)*.5+.003)
    u=x*np.sign(center[0])/rad[0]
    seam=-.032+.014*np.minimum(1.47,u*u)+.002*u
    strength=.818+.19*ramp(6.5,.1,k)
    travel=(seam-pivot-np.clip(y-pivot,-half,half)*strength)*ramp(.196,.081,abs(y-pivot))
    depth=.65*(y**2-(y+travel)**2)*.5/np.maximum(z,.111)
    around=ramp(.213,.161,abs(x))*ramp(.218,.107,abs(y))*ramp(-.102,-.043,z)
    blink=mesh.shapes['eyeBlink'+side]
    blink[ii]=np.stack([np.zeros_like(x),travel,depth],1)*around[:,None]

    # Transport nearby expression changes coherently around this closed
    # seam. Keep the brow and malar pad free to displace above/below it.
    attach=ramp(.193,.087,abs(y))*ramp(.213,.143,abs(x))*ramp(-.08,.026,z)
    samples=np.linspace(-.19,.19,63)
    factors=np.exp(-((samples[:,None]-x[edge])/.036)**2)
    factors/=np.maximum(factors.sum(1,keepdims=True),.0001)
    for key,delta in mesh.shapes.items():
        if key.startswith(('eyeBlink','eyeWide')):continue
        fragment=delta[ii]
        if not np.any(fragment):continue
        average=factors@fragment[edge]
        shared=np.stack([np.interp(x,samples,a) for a in average.T],1)
        amount=.60 if key=='eyeSquint'+side else 1.
        delta[ii]+=(shared-fragment)*(amount*attach)[:,None]

def head_mesh(fit,shapes,joints,lod=0):
    f,ft,tag=islands()
    uv=obj(T/'base.obj')[1]
    i,j,q,t=subset(f,ft,tag==0)
    # Rotate HM08 facial island and give the central facial features more texels.
    x,y=uv[j].T
    uv=np.c_[.5+.484*np.arcsinh((y-.48317)*10)/np.arcsinh(3.36),.5-.48*np.arcsinh((x-.84)*5.5)/np.arcsinh(1.11)]
    mesh=Mesh('Face',fit.v[i],q,uv,t,'Skin',bone_weight(joints,len(i)),{k:a[i] for k,a in shapes.items() if np.any(a[i])})
    if lod==0: mesh=mesh.subd()
    if fit.identity:
        from lip_seal import seal
        seal(mesh,i,q,lod)
        if not lod:
            from narrow_vowel import refine
            refine(fit,mesh,i,q)
            # The three export levels share these rows. Fit them before
            # decimation and before any additional hero-only edge points.
            from side_seal import refine as fit_turns
            fit_turns(mesh,i,q)
        from commissure import anchor
        anchor(fit,mesh,i,q,lod)
        if not lod:
            from pressure import condition_rolls
            import json
            report=condition_rolls(fit,mesh)
            (fit.cache/'lip-rolls.json').write_text(json.dumps(report,indent=2)+'\n')
    pairs=np.c_[mesh.f.ravel(),np.roll(mesh.f,-1,1).ravel()]
    _,first,count=np.unique(np.sort(pairs,axis=1),axis=0,return_index=True,return_counts=True)
    borders=np.unique(pairs[first[count==1]])
    W=neighbor(len(mesh.v),mesh.f)
    # Curve the upper and lower margins around the globe, carrying the
    # surrounding canthus with them. Use the same non-linear wrap in every
    # target, so that a lateral blink remains attached to the eyeball.
    for center,rad,lid in fit.eyes:
        sign=np.sign(center[0])
        verts=mesh.v
        d=verts-center
        idx=np.where((abs(d[:,0])<.33)&(abs(d[:,1])<.237)&(d[:,2]>-.046))[0]
        def adjust(p):
            x,y,z=(p-center).T
            u=x*sign
            upper=ramp(-.018,.034,y)
            zone=ramp(-.044,.033,z)*ramp(.310,.123,u)*ramp(.178,.033,abs(y))
            wing=ramp(.003,.128,u)*zone
            move=(.0071+.003*fit.cfg['age'])*wing
            x=x+move*sign
            y=y+wing*(.0045+.006*upper)
            z=z+zone*(.012*ramp(-.175,-.035,u))-wing*.041
            # A radial bound prevents the sclera escaping under the eye bag.
            # Add clearance for chords between open and closed blend targets.
            vec=np.c_[x,y,z]
            length=np.linalg.norm(vec,axis=1)
            dome=ramp(.118,.043,np.hypot(x,y))
            # Keep increasing radius through the thickness of the lid.
            # Clamping all six rings to the same globe radius folds the
            # material back through itself at the open inner margin.
            reserve=.004+.013*dome
            need=rad[0]+reserve+.28*(length-rad[0]+.048)-length
            push=.5*(need+np.hypot(need,.012))
            prop=ramp(.022,.114,z)
            direction=unit(vec)*(1-prop[:,None])+prop[:,None]*[0,0,1]
            amount=push/np.maximum(.35,(direction*unit(vec)).sum(1))
            return vec+direction*amount[:,None]+center
        rest=verts[idx].copy()
        verts[idx]=adjust(rest)
        for k,delta in mesh.shapes.items():
            if k.startswith(('eye','cheek','brow','nose','mouthSmile')):
                delta[idx]=adjust(rest+delta[idx])-verts[idx]

        side='Left' if sign==1 else 'Right'
        # The eye joint already carries the rotation. Preserve a little of
        # the gaze-dependent lid movement without dragging the entire bag.
        for gaze,factor in [('Out',.30),('In',.40),('Up',.52),('Down',.54)]:
            mesh.shapes['eyeLook'+gaze+side][idx]*=factor
        blink=mesh.shapes['eyeBlink'+side][idx]
        # Fit an envelope over the linear blend trajectories. A chord between
        # two safe endpoints can otherwise enter the cornea midway through.
        d=verts[idx]-center
        def compensate(delta,axis):
            axis=unit(np.array(axis))
            frame=[]
            for b in (0.,.21,.38,.50,.62,.78,1.):
                vec=d+delta+blink*b
                ray=unit(vec)
                desired=rad[0]+.0125*ramp(.841,1.,ray@axis)+.0045
                gap=desired-np.linalg.norm(vec,axis=1)
                frame.append(gap)
            need=np.maximum(0,np.max(frame,axis=0))
            along=ramp(.021,.098,d[:,2])[:,None]
            direction=unit(unit(d)*(1-along)+np.array([0.,0.,1.])*along)
            return direction*need[:,None]*1.18
        for gaze,axis in [('Out',[.302*sign,0,1]),('In',[-.32*sign,0,1]),('Up',[0,.247,1]),('Down',[0,-.243,1])]:
            key='eyeLook'+gaze+side
            mesh.shapes[key][idx]+=compensate(mesh.shapes[key][idx],axis)
        key='cheekSquint'+side
        combo=mesh.shapes[key][idx]*.66+mesh.shapes['noseSneer'+side][idx]*.77+mesh.shapes['browDown'+side][idx]
        mesh.shapes[key][idx]+=compensate(combo,[0,0,1])/.66

        if lod:
            # At the coarse levels a 7 mm chord between two safe vertices
            # can still cut through the eye during a tight squint. Sample
            # triangle interiors on the closed lid in the combined pose.
            tri=triangles(mesh.f)
            near=np.zeros(len(verts),bool)
            near[idx]=True
            tri=tri[near[tri].all(1)]
            rest=verts-center+mesh.shapes['eyeBlink'+side]+mesh.shapes['browDown'+side]
            contact=rest+.66*mesh.shapes[key]+.77*mesh.shapes['noseSneer'+side]
            grid=np.array([[a,b,4-a-b] for a in range(5) for b in range(5-a)])*.25
            patch=grid@contact[tri]
            clearance=rad[0]+.0018+.0125*ramp(.841,1.,unit(patch)[:,:,2])
            gap=np.maximum(0,(clearance-np.linalg.norm(patch,axis=2)).max(1))
            push=np.zeros(len(verts))
            for col in tri.T:np.maximum.at(push,col,gap)
            mesh.shapes[key]+=unit(contact)*(push*(1.12/.66))[:,None]

        # Turn the hidden cut edge inward as one continuous loop. Its
        # corresponding edge on the lid lining is copied from these vertices.
        inner=borders[np.linalg.norm(mesh.v[borders]-center,axis=1)<.215]
        vect=mesh.v[inner]-center
        thickness=.92
        if fit.identity:
            from character_fit import value
            thickness=value(fit,'eyes.lidThickness')[int(sign>0)]
        mesh.v[inner]-=unit(vect)*(.01*thickness*ramp(-.086,.034,vect[:,0]*sign))[:,None]
        lid_motion(mesh,inner,center,rad,side,W,lod)
        if fit.identity:
            import orbital
            orbital.fit_motion(fit,mesh,center,rad,inner,W,lod)
    if lod==0:
        # Ease the last bend of the outer canthus over the eyelid lining.
        x,y,z=mesh.v.T
        edge=abs(x)-fit.eyes[0][0][0]
        tight=ramp(.21,.127,edge)*ramp(.071,.117,edge)
        tight*=ramp(.114,.038,abs(y-fit.eye_y))*ramp(-.077,.019,z-fit.eyes[0][0][2])
        mesh.v+=.27*tight[:,None]*(W@mesh.v-mesh.v)
    if fit.identity:
        import palpebral
        for center,rad,lid in fit.eyes:
            sign=np.sign(center[0])
            arch,_,pupil=orbital.RINGS[int(sign>0)]
            points=np.asarray(fit.studies['neutral']['landmarks'])
            landmark=(points[arch[-1]]-points[pupil])*[sign,1.]
            palpebral.condition(mesh,lid,center,rad,lod,landmark,fit)
        if not lod and hasattr(fit,'lid_report'):
            from orbital_volume import fit_volume
            fit_volume(fit,mesh)
            from orbital_profile import adapt
            adapt(fit,mesh)
            from brow import fit_brow
            fit_brow(fit,mesh)
            import json
            from fold_motion import align
            transport=align(fit,mesh)
            (fit.cache/'crease-motion.json').write_text(json.dumps(transport,indent=2))
            from surface_guard import fair_nose,fair_auricle
            fair_auricle(fit,mesh)
            fair_nose(fit,mesh)
            orbital.measured(fit,mesh)
        orbital.separate_lids(mesh)
        if not lod and hasattr(fit,'lid_report'):
            from cheek_bed import condition
            condition(fit,mesh)
            orbital.drape(fit,mesh)
            orbital.fair_temple(fit,mesh)
    return mesh

def mouth_interior(fit,shapes,joints,lod,arches=None,skin=None,reference=None):
    # The tongue is fitted once to the closed arch. Its tip can move
    # independently of the jaw for consonants and for the tongueOut channel.
    name='tongue/tongue01'
    _,uv,f,ft,g=obj(T/name/'tongue01.obj')
    native=attached(name,fit.v)
    v=(native-fit.dental_origin)*100
    v[:,2]-=v[:,2].max()+19.5
    x,y,z=v.T
    # Fit the blade to the inner curve of the lower arch. The narrower
    # incisor section needs room for lateral jaw travel on both sides.
    width=fit.cfg.get('dentition',{}).get('archWidth',1)
    v[:,0]*=np.clip(.765*width,.693,.805)+.086*ramp(-45,-66,z)
    v[:,1]=y-np.percentile(y,98)+1.88+1.22*ramp(-.36,-.21,z/100)
    # A shallow median sulcus surrounded by two rounded compliant lobes.
    groove=np.exp(-((x+.48*np.sin(z*.12))/2.9)**2)*ramp(-21,-37,z)
    pads=np.exp(-((abs(x)-6.4)/6.7)**2)*np.exp(-((z+31)/15.)**2)
    v[:,1]+=1.92*pads-2.31*groove-.89*fit.cfg['age']
    v[:,1]-=1.1*ramp(11,19,abs(x))
    v[:,2]-=1.85*ramp(-49,-21,z)
    if fit.identity:
        from dentition import Arch
        arch=Arch(fit,True)
        arc=np.linspace(.15,54,112)
        medial=arch.place(arc,arc*0-5.,-6.)
        safe=np.interp(-z,-medial[:,2],medial[:,0])-.85
        # Fit the compliant blade to the medial wall of the measured arch.
        # Preserve its rounded section, including the underside.
        width_at=np.interp(-z,np.arange(16,87),gaussian_filter1d(
            [max([7.,*abs(x[abs(z+k)<3])]) for k in range(16,87)],2.))
        v[:,0]*=np.clip(safe/np.maximum(width_at,6.),.72,.94)
        v[:,2]-=1.45*ramp(-48,-24,z)
        from tongue import dorsum
        dorsum(fit,v)
        if arches:
            from lingual import floor_clearance
            floor_clearance(fit,v,arches)
        # Allow for lateral gliding of the mandibular molars and the
        # lip-side roll of the gingiva behind their distal surface.
        limit=12.95+.72*ramp(-25.,-45.,z)
        excess=.5*(abs(x)-limit+np.hypot(abs(x)-limit,1.92))
        x-=np.sign(x)*excess*ramp(-33.,-47.,z)*ramp(-77.,-58.,z)
    # Ease the unreachable rear and underside toward the atlas border. A
    # hard clamp would leave degenerate UVs and an undefined tangent.
    def compress(t):
        extra=np.maximum(np.abs(t-.5)-.412,0.)
        return t-np.sign(t-.5)*(extra-.077*np.tanh(extra/.077))
    uv=np.c_[compress(.5+x/46.),compress((-z-16.)/37.)]
    ft=f
    delta={}
    for k in ['jawOpen','jawForward','jawLeft','jawRight','tongueOut']:
        delta[k]=attached(name,fit.v+shapes[k])-native
    for k in ['jawOpen','jawForward','jawLeft','jawRight']:
        delta[k]*=[.51,.435,.294]
    from dentition import jaw_delta
    open_mandible=jaw_delta(fit,v)*.01
    mobility=ramp(-58,-23,z)
    delta['jawOpen'][:,2]=open_mandible[:,2]*(.68+.21*mobility)
    delta['jawOpen'][:,1]=open_mandible[:,1]*(.49+.067*mobility)
    # The dorsum follows the floor of the mouth as it drops, keeping a
    # shallow arc instead of a nearly vertical wall behind the incisors.
    delta['jawOpen'][:,1]-=.052*ramp(-76,-50,z)*ramp(-21,-47,z)
    if fit.identity:
        delta['__jawArc']=(jaw_delta(fit,v,.5)*.01-.5*open_mandible)*[.5,.57,.84]
        from dentition import jaw_samples
        for key,(t,u) in jaw_samples(fit).items():
            shift=(jaw_delta(fit,v,u)-jaw_delta(fit,v,t))*.01
            delta[key]=shift*[.64,.42,.86]
    for key,move in [('jawLeft',[4.53,-3.22,.42]),('jawRight',[-4.53,-3.22,.42]),('jawForward',[0,-4.22,5.86])]:
        delta[key]=ramp(-82,-43,z)[:,None]*np.array(move)*.01
    if fit.identity:
        from tongue import posture
        from compact_fit import tongue_targets
        oral=tongue_targets(fit)
        posture(oral,v,delta)
        from lingual import reach
        reach(oral,v,delta,arches,f)
        if arches:
            from lingual import seat
            seat(oral,v,f,delta,arches)
    # Raise and gather the tip behind the incisors before advancing it.
    # One hidden in-between lets the artist drive a single tongueOut value.
    # At t=.36 the tip is poised over the lower arch and the jaw is open.
    blade=ramp(-66,-37,z)
    thickness=(y+13.36-6.02*ramp(-22,-44,z))
    rest_y=-7.05+np.clip(.52*thickness,-2.36,2.50)
    held=(rest_y-y)*.01-.623*delta['jawOpen'][:,1]
    poised=np.c_[-.0034*x*blade,blade*held,np.zeros(len(v))]
    tip=ramp(-30,-21,z)
    out=poised.copy()
    out[:,1]+=.01*tip*(-3.27+.18*thickness)
    out[:,2]=.414*ramp(-61,-21,z)
    out[:,0]+=.0059*x*ramp(-35,-23,z)
    delta['tongueOut']=out
    delta['__tongueLift']=poised-.36*out
    visibility=(.052+.824*ramp(-60,-29,z))*(1-.44*ramp(9.,19,abs(x)))
    visibility*=1-.418*groove
    visibility*=.66+.34*ramp(-19,-11,y)
    if fit.identity:
        visibility=(.24+.735*ramp(-68,-24,z))*(1.-.36*ramp(10,19,abs(x)))
        visibility*=1.-.37*groove
    colors=visibility[:,None]*[1,.89,.95]
    tongue=Mesh('Tongue',v*.01+fit.dental_origin,f,uv,ft,'Tongue',bone_weight(joints,len(v)),delta,colors=colors)
    if lod==0:
        tongue=tongue.subd()
    elif fit.identity:
        # Keep the tongue on the same smoothed surface at distance. The
        # coarse cage alone can expose a point past the lower molars.
        from base import catmull
        M,_=catmull(len(tongue.v),tongue.f)
        stencil=M[:len(tongue.v)]
        tongue.v=stencil@tongue.v
        tongue.shapes={k:stencil@v for k,v in tongue.shapes.items()}
        tongue.colors=stencil@tongue.colors
    if fit.identity and skin is not None and arches:
        from lingual import excursion,preserve_enamel
        preserve_enamel(fit,tongue,skin,arches,lod)
        excursion(fit,tongue,skin,arches,lod)
    parts=[tongue]
    f,ft,tag=islands()
    i,j,q,t=subset(f,ft,tag==1)
    uv=obj(T/'base.obj')[1]
    # Keep a soft red bounce at the oral commissures. Inside the cavity
    # visibility falls off with depth and toward the throat.
    mx,my,mz=((fit.v[i]-fit.dental_origin)*100).T
    light=(.067+.92*ramp(-68,-11,mz))*(.71+.28*ramp(4,27,abs(mx)))
    light*=.65+.35*ramp(26,3,abs(my))
    cavity=light[:,None]*[1.,.945,.84]
    lining=fit.v[i]
    if fit.identity:
        from tongue import mucosa
        lining,cavity=mucosa(fit,i,cavity)
    # Split materials must share the same interpolated boundary in every
    # shape. The open boundary stencil is identical on the two charts.
    if fit.identity:
        lip=np.isin(i,np.unique(f[tag==0]))
        lining[lip]=fit.v[i[lip]]
    inner=Mesh('Mouth',lining,q,uv[j],t,'Mouth',bone_weight(joints,len(i)),
               {k:a[i] for k,a in shapes.items() if np.any(a[i])},colors=cavity)
    if fit.identity and lod:
        from distance import lining as match_border
        match_border(i,inner.shapes)
    if fit.identity:
        from distance import oral_wall
        inner=oral_wall(inner,lip)
        if skin is not None and arches:
            from buccal import fit_lining
            inner=fit_lining(fit,inner,skin,arches,tongue,reference)
    parts.append(inner)
    return parts

def eye_geometry(fit,joints,lod):
    for center,radius,lid in fit.eyes:
        side='Left' if center[0]>0 else 'Right'
        # Polar axis through the pupil. UV samples a flat iris and compresses the unseen rear.
        n,m=[(44,17),(32,18),(18,10)][lod]
        if lod==0:
            # Keep full polar resolution through the cornea and equator.
            # The few remaining caps close the globe behind the socket.
            theta=np.r_[np.arange(14),15.1,18.,22.,27.][:,None]*(np.pi/27.)
        else:
            theta=np.linspace(0,np.pi,m+1)[:,None]
        phi=np.arange(n)*np.pi*2/n
        unitEye=np.stack(np.broadcast_arrays(np.sin(theta)*np.cos(phi),np.sin(theta)*np.sin(phi),np.cos(theta)),axis=-1).reshape(-1,3)
        idx=np.arange(m*n)
        ring=idx//n*n+(idx+1)%n
        f=np.stack([idx,idx+n,ring+n,ring],axis=1)
        # The duplicated pole vertices in the parametric grid are one point.
        f=triangles(f)
        f[f<n]=0
        f[f>=m*n]=m*n
        f=f[(f!=np.roll(f,1,axis=1)).all(1)]
        # A spherical sclera permits any gaze direction. Retain the original
        # physical iris width when adapting the radius of the visible globe.
        v=center+unitEye*radius
        # Curvature of the cornea is steeper than the globe. Make the
        # anterior cap tangent to the sclera at the limbus.
        v[:,2]+=.0125*ramp(.842,1.,unitEye[:,2])
        uv=.5+unitEye[:,:2]*(radius[:2]/[.1645,.154])*.49
        w=bone_weight(joints,len(v),'Eye'+side)
        yield Mesh('Eye'+side,v,f,uv,f,'Iris',w,custom_n=unit(unitEye/radius))

def neck_mesh(fit,joints,weights,lod):
    f,ft,tag=islands()
    uv=obj(T/'base.obj')[1]
    center=fit.v[f].mean(1)
    choose=(tag==2)&(center[:,1]>fit.eye_y-1.94)&(abs(center[:,0])<1.10)
    i,j,q,t=subset(f,ft,choose)
    neckW=weights[i].copy()
    edge=np.isin(i,np.unique(f[tag==0]))
    neckW[edge]=bone_weight(joints,edge.sum())
    coords=uv[j]
    coords=(coords-coords.min(0))/np.ptp(coords,axis=0)*.95+.025
    neck=Mesh('Neck',fit.v[i],q,coords,t,'Neck',neckW)
    return neck.subd() if lod==0 else neck

def join_skin(face,neck):
    """Match shading, skinning, jaw deltas and normals on the chart boundary."""
    d,idx=cKDTree(face.v).query(neck.v)
    seam=np.where(d<1e-6)[0]
    other=idx[seam]
    if len(seam)<24:raise ValueError('Head and neck chart boundary mismatch')
    neck.w[seam]=face.w[other]
    fn=normals(face.v,face.f)
    nn=normals(neck.v,neck.f)
    welded=unit(fn[other]+nn[seam])
    fn[other]=welded
    nn[seam]=welded
    face.custom_n=fn
    neck.custom_n=nn
    from throat_motion import attachment
    field=attachment(neck.v*100.,seam)
    for k,target in face.shapes.items():
        if np.max(abs(target[other]))<1e-7:continue
        neck.shapes[k]=field@target[other]
    return len(seam)
