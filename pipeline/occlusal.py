"""Learn independent upper and lower arc priors from frontal and occlusal studies.
The unobserved, inward-facing parts of a crown remain authored geometry.
"""
import json
import cv2,numpy as np
from PIL import Image
from scipy.optimize import least_squares
from enamel import measure,pull_outline,extend

COLORS=[1,2,4,3,5]
def study(fit):
    folder=fit.d/'performance'
    mask=folder/'arches-mask.png'
    if not mask.is_file():return None,None
    image=np.asarray(Image.open(folder/'arches.png').convert('RGB').resize((2048,2048),Image.Resampling.LANCZOS))
    seg=np.asarray(Image.open(mask).convert('RGB').resize((2048,2048),Image.Resampling.NEAREST))
    return image,(seg>128).astype('B')@np.uint8([1,2,4])

def regions(section,label):
    binary=(section==label).astype('B')
    n,ids,stats,centers=cv2.connectedComponentsWithStats(binary)
    boxes=[]
    for i,(x,y,w,h,area) in enumerate(stats[1:],1):
        if area<820 or w<16 or h<20:continue
        region=ids==i
        boxes.append((centers[i],np.array([w,h]),region))
    return sorted(boxes,key=lambda p:p[0][0])

def front_shapes(fit):
    image,mask=study(fit)
    teeth={}
    if mask is None:return teeth
    # Lower incisor masks often touch at the bite plane. Split by the valley
    # of the central contact, then isolate the connected crown on each side.
    lab=mask[:1024,:1024]
    x,y=np.meshgrid(np.arange(1024),np.arange(1024))
    items=regions(lab,1)
    if len(items)<2:return teeth
    edges=np.where(lab==1)[0]
    lo,hi=np.percentile(edges,[1,99])
    band=np.arange(int(lo+.38*(hi-lo)),int(lo+.72*(hi-lo)))
    seam=band[np.argmin((lab[band]==1).sum(1))]
    mid=int(np.mean(np.where(lab==1)[1]))
    for side in (-1,1):
        for i,k in enumerate(COLORS[:3]):
            offset=[0,10,19][i]
            floor=seam-offset
            for lower in (False,True):
                roi=(lab==k)&(((y>=floor) if lower else (y<floor)))&((x-mid)*side>0)
                n,ids,stats,_=cv2.connectedComponentsWithStats(roi.astype('B'))
                if n<2:continue
                idx=1+np.argmax(stats[1:,4])
                if stats[idx,4]<1000:continue
                m=np.uint8(ids==idx)
                if lower:m=m[::-1].copy()
                try:profile,box=pull_outline(m)
                except ValueError:continue
                l,t,r,b=box
                if not .34<(r-l)/(b-t)<1.36:continue
                quadrant=image[:1024,:1024]
                if lower:quadrant=quadrant[::-1]
                rgb=quadrant[t:b+1,l:r+1].astype('f')
                valid=cv2.erode(m,np.ones((7,7),'B'))[t:b+1,l:r+1]
                if not valid.any():continue
                teeth[side,i,lower]=dict(box=box,profile=profile,rgb=np.median(rgb[valid>0],0),raw=extend(rgb,valid),source='arches')
    return teeth

def path(s,k0,k1,turn):
    tangent=np.minimum(k0*s+k1*np.maximum(s-turn,0),1.51)
    return np.cumsum(np.c_[np.cos(tangent),np.sin(tangent)]*np.gradient(s)[:,None],axis=0)-[s[1],0]

def estimate_path(section,mm,lower,prior):
    centers=[]
    for k in COLORS:
        for mid,size,mask in regions(section,k):
            if k in (3,5) and size[1]>224:continue
            centers.append((mid,k,size))
    incisors=[m for m,k,size in centers if k==1]
    if len(incisors)!=2:return prior,None,0.
    origin=np.mean(incisors,axis=0)
    scale=np.clip(mm/np.linalg.norm(incisors[0]-incisors[1]),.045,.069)
    data=[]
    for mid,k,size in centers:
        # Project the buccal contour from the centre of each molar.
        x,z=(mid-origin)*[scale,-scale if lower else scale]
        z+=1.35
        x=abs(x)+(.38 if k==4 else .16*size[0]*scale if k in (3,5) else .0)
        data.append([x,z])
    if len(data)<8:return prior,None,0.
    data=np.array(data)
    s=np.linspace(0,79,500)
    def residual(p):
        xy=path(s,*p)
        indices=np.argmin(((data[:,None,:]-xy)**2).sum(-1),axis=1)
        return np.r_[(data-xy[indices]).ravel(),(p-prior)*[310,177,.79]]
    m=least_squares(residual,prior,bounds=([.012,.021,7.5],[.035,.059,16.]),loss='soft_l1')
    med=np.median(np.linalg.norm(m.fun[:-3].reshape(-1,2),axis=1))
    w=np.clip(1.-med/4.5,.23,.85)
    # Occlusal study gives the centre path. The modelling curve is the
    # outer enamel, with room inside it for the tongue and mouth floor.
    p=prior*(1-w)+m.x*w
    p[0]*=.87 if lower else .88
    p[1]*=.90
    p[2]+=1.9 if lower else 1.15
    return p,round(float(med),3),float(w)

def infer(fit,poses):
    age=fit.cfg['age']
    folder=fit.d/'performance'
    cfg=fit.cfg['dentition']
    old=measure(fit)
    studies=front_shapes(fit)
    image,label=study(fit)
    if label is None:raise ValueError('Missing performance/arches-mask.png for fit')
    mouths={k:v['mouth'] for k,v in poses.items()}
    edge=[mouths[k]['upperEdge'] for k in ('full','gentle','stretch','parted','jaw')
              if k in mouths and mouths[k].get('upperEdge') is not None]
    rest=mouths['neutral']['lips'][1][20]
    def observed(i,field,prior):
        samples=[tooth[field] for (_,index),tooth in old.items() if index==i]
        return float(np.mean(samples)) if samples else prior
    h=observed(0,'height',9.1)
    w=observed(0,'width',8.54)
    # The macro crop exaggerates central width. Calibrate to the full head
    # at the same aperture, keeping an envelope around the measured value.
    aperture=mouths['stretch']['width']
    weight=np.clip(aperture*.129/w,.886,.987)
    height=np.clip(mouths['full'].get('exposure',h)/h,.89,1.)
    upper=[[8.54,6.52,7.1,7.10,7.03,10.03,9.52],[9.1,7.92,8.35,7.1,7.,7.14,6.95]]
    lower=[[5.25,5.76,6.64,7.01,7.36,9.92,9.4],[7.68,7.39,8.32,7.4,7.23,7.22,7.15]]
    for i in range(3):
        upper[0][i]=observed(i,'width',upper[0][i])*(weight if i==0 else .44+.56*weight)
        upper[1][i]=observed(i,'height',upper[1][i])*(height if i==0 else .46+.54*height)
    from crown_study import dimensions
    contacts=dimensions(fit,poses,upper)
    sizes={}
    for side in (-1,1):
        if (side,0,False) not in studies:continue
        a,b,c,d=studies[side,0,False]['box']
        scale=upper[0][0]/(c-a)
        for i in range(3):
            t=studies.get((side,i,True))
            if t is None:continue
            a,b,c,d=t['box']
            m=np.array([c-a,d-b])*scale*[1.04+i*.117,1.08]
            sizes[side,i]=m
    for i in range(3):
        obs=[t for (s,j),t in sizes.items() if i==j]
        for j in (0,1):
            mean=lower[j][i]
            if obs:lower[j][i]=.32*mean+.68*float(np.clip(np.mean(obs,axis=0)[j],.84*mean,1.12*mean))
            lower[j][i]*=1-(.035 if j==1 else .018)*age
    k0=(.016+.005*age)/cfg['archWidth']
    prior=np.array([k0,.038/cfg['archWidth'],12*cfg['archWidth']])
    upper_curve,e_top,w_top=estimate_path(label[1024:,:1024],upper[0][0],False,prior)
    lower_curve,e_low,w_low=estimate_path(label[1024:,1024:],lower[0][0],True,prior*[1.07,1.06,.89])
    for group,curve in ((upper,upper_curve),(lower,lower_curve)):
        # Posterior sizes follow this arch's overall tooth proportions, with
        # deliberately weaker influence than the visible anterior crowns.
        factor=np.clip(np.mean(group[0][:3])/(5.86 if group is lower else 7.4),.94,1.04)
        for j in (0,1):
            for i in range(3,7):group[j][i]*=factor*(1.-age*.030*j)
    # Gingival color is less certain than measured skin color. Mix a linear
    # estimate with the recipe under-paint, avoiding contact shadows.
    roi=(label[:1024,:1024]==6).astype('B')
    gum=image[:1024,:1024][cv2.erode(roi,np.ones((7,7),'B'))>0]
    gum0=np.array(cfg.get('gum',[.31,.084,.071]))
    tone=(((np.median(gum,axis=0)/255+.055)/1.055)**2.4) if len(gum)>500 else gum0
    gum=.56*gum0+.44*tone
    incisor=float(np.median(edge)-rest) if edge else cfg['upperEdge']
    # Repeated high-confidence incisor edges should outweigh the authored
    # dental recess. Older, worn teeth can end near the relaxed wet line.
    spread=np.median(abs(np.asarray(edge)-np.median(edge))) if len(edge)>2 else 1.2
    reliable=np.clip(.99-.38*spread,.51,.95)
    return dict(contacts=contacts,upper=upper,lower=lower,upperCurve=upper_curve,lowerCurve=lower_curve,curveErrors=[e_top,e_low],
                curveConfidence=[w_top,w_low],gum=gum,
                upperEdge=reliable*np.clip(incisor,-3.15,.22)+(1.-reliable)*cfg['upperEdge'],
                lowerEdge=cfg['lowerEdge']-.22*age+.41+.23*age,
                overjet=2.76+.74*age+.17*(w-8.5),spacing=cfg['gap']*(1.15+.35*age),
                angle=3.+4.8*(1.-age),gingivalScallop=.199-.045*age,thickness=.91+.18*(1.-age))


def lower_exposure(obs,data,x,ids,valid,residual):
    """Match the exposed height above the lower lip in a frontal stretch.

    A high last molar can be visible through the buccal corridor while the
    teeth in front of it are hidden. Measure the intervening lip in the
    parent capture, on both sides. Work relative to the incisor band as
    one tilted image does not determine the absolute bite plane.
    """
    pair=obs.get('pairedEnamel',{})
    if pair.get('confidence',0)<.62 or data.ndim!=2 or len(data)<20 or data.shape[1]!=3:return
    q,hi,lo=data.T
    if not np.isfinite(data).all() or np.any(np.diff(q)<.4):return
    borders=np.asarray(pair.get('lowerBorders',[]))
    if (borders.ndim!=2 or len(borders)<16 or borders.shape[1]!=3 or
            not np.isfinite(borders).all() or np.any(np.diff(borders[:,0])<.4)):return
    # Only use actual paired columns. Do not interpolate a margin through
    # weak and missing observations in the posterior region.
    i=np.searchsorted(borders[:,0],q).clip(0,len(borders)-1)
    match,edge,margin=borders[i].T
    lip=np.interp(q,np.linspace(obs['left'],obs['right'],41),obs['lips'][2])
    height=residual-(margin-lip)
    ok=valid&(q==match)&(abs(hi-edge)<.01)&(abs(lo-margin)<.96)&np.isfinite(height)
    mid=ok&(abs(x)<6.)&np.isin(ids,[14,15,21,22])
    if min(np.sum(mid&(sign*x>0.)) for sign in (-1,1))<5:return
    center=np.median(height[mid])
    if np.median(abs(height[mid]-center))>.46:return
    for i in (4,5,6):
        matches=[]
        for tooth in (14+i,21+i):
            keep=ok&(abs(x)>15.8)&(abs(x)<22.5)&(ids==tooth)
            if keep.sum()<3 or np.ptp(q[keep])<1.1:break
            gap=height[keep]-center
            shift=float(np.median(gap))
            if np.median(abs(gap-shift))>.68 or not -3.2<shift<-.54:break
            matches.append((tooth,int(keep.sum()),shift))
        if len(matches)==2 and abs(matches[0][2]-matches[1][2])<.9:
            return dict(teeth=[p[0] for p in matches],
                        counts=[p[1] for p in matches],
                        deltaMm=[round(p[2],4) for p in matches])


def crown_fit(fit,teeth,lateral=False):
    """Refine the bite plane with observed incisal and occlusal edges.

    Each frame retains a possible vertical registration offset. At no point
    are teeth allowed to change length as a function of the expression.
    Constrain the adjustments by the actual opposing occlusal tables.
    """
    from scipy.optimize import minimize
    from raster import raster
    from articulation import pose_weights
    # A unique atlas tile for each crown is part of the dental topology.
    tile=(teeth.uv*[8,-4]+[0,4]).astype(int)
    index=tile[:,1]*7+tile[:,0]
    if len(set(index))!=28:raise ValueError('Dental atlas assignment')
    initial=(teeth.v-fit.dental_origin)*100
    tol=.284
    # Estimate the projected vertical gap in lateral contact at rest.
    depth=[];ids=[]
    for lower in (False,True):
        tri=teeth.f[(index[teeth.f[:,0]]>=14)==lower]
        p=initial[:,[0,2,1]]*[9.,-9.,1. if lower else -1.]+[290.,42.,0]
        hit,bc,z=raster(p,tri,580,600)
        depth.append(z)
        ids.append(index[tri[hit,0]])
    gap=-depth[0]-depth[1]
    contact=lateral and bool(fit.identity.get('sideContact'))
    near=gap<(8. if contact else 4.2)
    pairs=np.unique(np.stack([v[near] for v in ids],1),axis=0)
    constraints=[];posterior=[];closest={}
    for a,b in pairs:
        free=np.min(gap[(ids[0]==a)&(ids[1]==b)&near])
        I=np.zeros(28);I[a]=1.;I[b]=-1.
        constraints.append((I,free-tol))
        if min(a%7,b%7)>=2:
            if contact:
                for i in (a,b):
                    if i not in closest or closest[i][0]>free:closest[i]=free,a,b
            elif free<3.12:posterior.append((a,b,.53-free))
    # A molar often overlaps more than one opposing tooth. Only the
    # closest opposing cusp provides a contact target for that crown.
    if contact:
        for free,a,b in sorted(set(closest.values())):
            posterior.append((a,b,.46-free))
    # A contact viewed from the front is not a physical intersection.
    # Measure projected gaps independently of the vertical occlusal test.
    # A small inset accounts for the bevel and for occlusion by the upper
    # row. Favour the incisor pair and the anterior cheek teeth.
    joint=[]
    cols=np.linspace(-22.8,22.8,111)
    silhouettes=[]
    for lower in (False,True):
        tri=teeth.f[(index[teeth.f[:,0]]>=14)==lower]
        u=initial*[15.,-15.,1.]+[452,278,0]
        hit,bc,z=raster(u,tri,904,580)
        xx=np.rint(cols*15+452).astype(int)
        mask=hit[:,xx]>=0
        row=mask.argmax(0) if lower else 579-mask[::-1].argmax(0)
        silhouettes.append(((278.-row)/15.,index[tri[hit[row,xx],0]],mask.any(0)))
    (up,i,ok),(lo,j,valid)=silhouettes
    for a,b in np.unique(np.stack((i[ok&valid],j[ok&valid]),1),axis=0):
        use=ok&valid&(i==a)&(j==b)
        if use.sum()<3:continue
        axis=abs(cols[use].mean())
        if axis>21.6:continue
        goal=np.interp(axis,[0.,7.,13.,18.,22.],[-.92,-.75,-.345,-.15,.03])
        gap=np.median((up-lo)[use])
        joint.append((a,b,goal-gap,min(1.,.21*use.sum())))
    anchors=[];weights=[]
    # Fit the envelope, retaining the relative height of adjacent teeth.
    for key in ('full','gentle','laugh','stretch','jaw','E','A'):
        if key not in fit.studies:continue
        obs=fit.studies[key]['mouth']
        w=pose_weights()[key]
        v=initial+100*sum(teeth.shapes[k]*a for k,a in w.items() if k in teeth.shapes)
        for lower,region in enumerate(('maxilla','mandible')):
            rows=obs.get('regions',{}).get(region)
            observation_weight=obs['confidence']
            if not rows:
                # This evidence constrains only the incisal line. It is
                # never a substitute for a full lip or gum observation.
                paired=obs.get('pairedEnamel',{})
                rows=paired.get('edges',{}).get(region)
                observation_weight=.71*paired.get('confidence',0.)
            if not rows:continue
            data=np.array(rows)
            tri=teeth.f[(index[teeth.f[:,0]]>=14)==bool(lower)]
            u=v*[13.,-13.,1.]+[434,184,0]
            hit,bc,z=raster(u,tri,868,602)
            x=data[:,0]-fit.dental_origin[0]*100
            y=data[:,1 if lower else 2]-(fit.dental_origin[1]-fit.eye_y)*100
            xx=np.rint(x*13+434).astype(int).clip(0,867)
            mask=hit[:,xx]>=0
            row=mask.argmax(0) if lower else 601-mask[::-1].argmax(0)
            valid=mask.any(0)&(abs(x)<26.)
            central=valid&(abs(x)<7.3)
            if central.sum()<4:continue
            residual=y-(184.-row)/13.
            offset=np.median(residual[central])
            # The lower arch moves with each recorded pose. The upper one
            # stays with the skull. Preserve its measured vertical register
            # when several central columns have a coherent residual.
            spread=np.median(abs(residual[central]-offset))
            support=np.clip((.78-spread)/.47,0,1)*np.clip((central.sum()-3)/4,0,1)
            support*=np.clip((2.3-abs(offset))/1.2,0,1)
            residual-=np.clip(offset,-3.3,3.3)*(.98 if lower else .79-.70*support)
            crown=index[tri[hit[row,xx],0]]
            edge=None
            if (lower and lateral and key=='stretch' and obs.get('pairedEnamel')
                    and not obs.get('regions',{}).get('mandible')):
                edge=lower_exposure(obs,data,x,crown,valid,residual)
                if edge:fit.identity['lowerExposure']=edge
            for i in np.unique(crown[valid]):
                if edge and i in edge['teeth']:
                    supplied=edge['deltaMm'][edge['teeth'].index(i)]
                    # The repeated boundaries replace the single-edge
                    # vote. Keep all opposing-contact and neighbour terms.
                    anchors.append([i,max(-.82,.61*supplied)])
                    weights.append(3.*obs['pairedEnamel']['confidence'])
                    continue
                ok=(crown==i)&valid
                confidence={'full':1.4,'gentle':1.12,'stretch':.85,'laugh':.69}.get(key,.36)
                weight=confidence*observation_weight/(1.+(.5*offset)**2)
                weight*=min(1.,.44*ok.sum())
                anchors.append([i,np.median(residual[ok])])
                weights.append(weight)
    if lateral:
        from posterior import anchors as angled
        for tooth,offset,w in angled(fit,teeth):
            anchors.append([tooth,offset])
            weights.append(1.46*w)
    if not anchors:return np.zeros(28)
    rows,aim=np.array(anchors).T
    rows=rows.astype(int)
    weights=np.array(weights)
    def energy(x):
        residual=x[rows]-aim
        reg=x.reshape(2,2,7)
        soft=np.sum((np.hypot(.68,residual)-.68)*weights)*1.36
        symmetry=np.sum((reg[:,0]-reg[:,1])**2)
        paired=sum(w*(np.hypot(.36,x[i]-x[j]-target)-.36) for i,j,target,w in joint)
        cusp=sum(np.hypot(.34,x[i]-x[j]-target)-.34 for i,j,target in posterior)
        return soft+1.27*paired+(2.98 if contact else .84)*cusp+.107*(x@x)+.18*symmetry+.21*np.sum(np.diff(reg,axis=-1)**2)
    conditions=[]
    if constraints:
        C=np.stack([m[0] for m in constraints])
        h=np.array([m[1] for m in constraints])
        conditions=[dict(type='ineq',fun=lambda x:C@x+h,jac=lambda x:C)]
    limit=[.82,.83,1.15,1.35,1.36,1.14,.86]*2+[.43,.57,.72,.97,.94,.87,.82]*2
    if contact:
        limit=[.82,.83,1.15,1.35,1.53,1.98,2.38]*2+[.43,.57,.92,1.24,1.68,1.96,2.42]*2
    result=minimize(energy,np.zeros(28),method='SLSQP',constraints=conditions,
                    bounds=[(-k,k) for k in limit],options={'ftol':1.e-9})
    if not result.success:raise RuntimeError('No feasible occlusal fit '+result.message)
    return np.round(result.x,5)


def paired_exposure(pair,x,ids,valid,span):
    """Conservative lower bound from a single frame with two verified borders.

    Compare measurements once per source column. The macro, RGB and label
    describe the same pose. Neither a short visible crown nor a discrepancy
    on just one side provides a reliable signal for changing the gumline.
    """
    result=np.zeros(14)
    if not pair or pair.get('confidence',0)<.62:return result
    rows=np.asarray(pair.get('crowns',[]))
    if rows.ndim!=2 or len(rows)<12 or rows.shape[1]!=3 or not np.isfinite(rows).all():return result
    axis,top,edge=rows.T
    if np.any(np.diff(axis)<.4):return result
    projected=np.interp(axis,x,span)
    for left,right in ((0,7),(1,8)):
        residual=[]
        for i in (left,right):
            in_tooth=valid&(ids==i)
            if in_tooth.sum()<3 or np.ptp(x[in_tooth])<3.:break
            u,v=np.quantile(x[in_tooth],[.145,.855])
            band=(axis>=u)&(axis<=v)
            if band.sum()<(5 if left==0 else 4) or np.ptp(axis[band])<.56*(v-u):break
            error=(top-edge-projected)[band]
            med=np.median(error)
            if med<.14 or med>1.82 or np.median(abs(error-med))>.8:break
            residual.append(med)
        if len(residual)!=2 or abs(residual[1]-residual[0])>.87:continue
        # Share the evidence across the pair. Keep the centre line and
        # edge clearance, which are constrained independently.
        delta=np.mean(residual)
        if delta>.32:result[[left,right]]=min(.98,.86*pair['confidence']*delta)
    return result


def crown_exposure(fit,arches):
    """Fit visible enamel after seating the gums on the actual dental arcade.

    A measured crown height describes visible enamel. Some of an authored
    crown is covered by the gum and some by the lip. Use those observations
    as lower bounds unless we can see gum above this particular column.
    The cutting edge stays fixed. All samples of a tooth share one height.
    """
    from base import triangles
    from raster import raster
    teeth,gum=arches
    zero=np.array([434.,203.,0.])
    density=15.
    samples=[]
    for part in (teeth,gum):
        p=(part.v-fit.dental_origin)*100.
        faces=triangles(part.f)
        upper=np.linalg.norm(part.shapes['jawOpen'],axis=1)<1.e-6
        tri=faces[upper[faces[:,0]]]
        hit,bc,z=raster(p*[density,-density,1.]+zero,tri,868,484)
        samples.append(z)
        if part is teeth:
            cells=(part.uv*[8.,-4.]+[0.,4.]).astype(int)
            tooth=(cells[:,1]*7+cells[:,0])[tri[hit,0]]
    visible=(samples[0]>samples[1])&(samples[0]>-240.)
    first=visible.argmax(0)
    last=len(visible)-1-visible[::-1].argmax(0)
    span=(last-first+1)/density
    cols=np.arange(visible.shape[1])
    ids=tooth[(first+last)//2,cols]
    valid=visible.any(0)&(span>3.)
    x=(cols-zero[0]+.5)/density+100.*fit.dental_origin[0]
    observations=[[] for _ in range(14)]
    for key,pose in fit.studies.items():
        m=pose['mouth']
        area=np.array(m.get('regions',{}).get('maxilla',[]))
        if m['confidence']<.62 or len(area)<6 or m['aperture']<5.:continue
        axis,y0,y1=area[np.argsort(area[:,0])].T
        a,b=[np.interp(x,axis,c) for c in (y0,y1)]
        lip=np.interp(x,np.linspace(m['left'],m['right'],41),m['lips'][1])
        separation=lip-a
        indices=np.searchsorted(axis,x).clip(1,len(axis)-1)
        reliable=valid&(x>axis[0])&(x<axis[-1])&(axis[indices]-axis[indices-1]<3.4)
        for i in [0,1,2,7,8,9]:
            take=valid&(ids==i)
            if np.sum(take)<density*1.1:continue
            u,v=np.quantile(x[take],[.21,.79])
            band=reliable&take&(x>=u)&(x<=v)
            if np.sum(band)<density*.83:continue
            observed=np.median((a-b)[band])
            measured=np.median(span[band])
            error=observed-measured
            if abs(error)>2.05 or observed<4.2:continue
            uncovered=bool(np.median(separation[band])>.37)
            if uncovered or error>0.:
                observations[i].append((key,error,uncovered))
    correction=np.zeros(14)
    for i,obs in enumerate(observations):
        open_rows=[err for _,err,seen in obs if seen]
        if len(open_rows)>=2:
            correction[i]=np.median(open_rows)
        elif len(obs)>=2:
            correction[i]=.8*np.median([max(0.,v) for _,v,_ in obs])
    bias=correction.reshape(2,7)
    shared=bias.mean(0)
    # A narrow, partially concealed canine offers less vertical evidence.
    bias[:,:3]=(.74*bias[:,:3]+.26*shared[:3])*[1.04,.87,.61]
    if not any(observations):
        pair=fit.studies.get('stretch',{}).get('mouth',{}).get('pairedEnamel')
        correction=paired_exposure(pair,x,ids,valid,span)
        for i in np.flatnonzero(correction):
            observations[i].append(('stretch',float(correction[i]),False))
    return np.round(correction.clip(-.46,1.26),5),observations
