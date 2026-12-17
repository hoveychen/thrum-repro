"""Motion, material and visibility tests using synthetic observations."""
import sys,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'pipeline'),str(ROOT/'scripts')]
from corner_profile import INSET,section,shared,visible_lining,lining_prior
from check_corner_light import screen,tooth_cover
from check_corners import trace,defects,background,interface,backing
from corner_check import ANGLES,POSES,TRANSITIONS,valid_corners,valid_lining,exposure_tag
from oral_light import contact_contrast
from check_oral_material import contact
from dentition import posterior_profile
from stretch_enamel import lift_margin
from cheek_contour import arch_limit
from motion_prior import corner_travel


class CornerArc(unittest.TestCase):
    def test_lower_cheek_trim_keeps_locked_faces_fixed_before_scoring(self):
        from buccal import adjust
        # A returning fold has an active low edge and a pinned high edge.
        # A bow correction includes both edges even where the drop is zero.
        u=np.repeat(np.arange(21.,27.)[:,None],3,1)
        nodes=np.arange(u.size).reshape(u.shape)
        base=np.zeros((u.size,3))
        base[nodes[3:],1]=-5.
        base[:,2]=5.
        fixed=nodes[0]
        seed=np.zeros((*nodes.shape,3))
        seed[3:,:,2]=1.
        locked=np.array([True,False])
        seen=[]
        def verify(change):
            seen.append(np.max(np.abs(change[fixed])))
            return np.zeros_like(locked)
        layer=SimpleNamespace(test=verify)
        guard=SimpleNamespace(peak=lambda i:layer,faces=nodes[[0,-1]])
        def score(v,*args,**kw):return -v[nodes[-1],1].sum()
        arc=np.array([[0.,0.],[.5,1.]])
        for side in (-1,1):
            candidates=adjust(base,(side,None,nodes,u),(arc,None,score),guard,locked,0,
                                (seed,np.zeros_like(seed)),'lower',np.zeros(3),False)
            self.assertGreater(len(candidates),1)
            self.assertEqual(max(seen),0.)
            self.assertTrue(all(not move[0].any() for _,move,_ in candidates))
            self.assertTrue(any(move[-1,:,1].any() for _,move,_ in candidates))
        self.assertFalse(seed[:3].any())

    def test_distance_levels_share_a_fit_only_on_identical_inputs(self):
        from buccal import solve_key
        data={name:(np.ones((4,3)),np.arange(3)[None],{'__A':np.eye(3)})
              for name in ('Face','Mouth','Teeth','Gingiva','Tongue')}
        rail=(-1,np.array([1,2]),np.arange(6)[::2],np.ones(3))
        p=np.zeros((2,3))
        delta={'__full':p.copy()}
        def revision(width=6.):return solve_key(data,[rail],p,delta,width)
        h=revision()
        self.assertEqual(h,revision())
        self.assertNotEqual(h,revision(7.))
        for a in (data['Face'][0],data['Teeth'][1],data['Mouth'][2]['__A'],
                  data['Tongue'][0],rail[2],p,delta['__full']):
            a.flat[0]+=1
            self.assertNotEqual(h,revision())
            a.flat[0]-=1
        self.assertEqual(h,revision())

    def test_hinge_corrections_only_touch_mobile_unpinned_knots(self):
        from lining_arc import candidates
        from voice_lining import support
        u=np.repeat(np.arange(18.,36.,.25)[:,None],3,1)
        ids=np.arange(u.size).reshape(u.shape)
        high=np.full((u.size,3),4.)
        low=np.zeros_like(high)
        low[ids[u<29.]]=3.
        motion={'__lining_A':low,'__lining_hinge':low}
        limit=np.where((u>=24.)&(u<=25.),0.,1.)
        rail=(-1,None,ids,u)
        trial=next(candidates(rail,limit,motion))
        moved=np.linalg.norm(trial,axis=2)>0
        self.assertTrue(moved.any())
        self.assertFalse(moved[u>=29.].any())
        self.assertFalse(moved[limit==0.].any())
        motion['__lining_A']=high
        trial=next(candidates(rail,limit,motion))
        self.assertFalse(trial[~np.isin(ids,support(ids,u))].any())

    def test_early_jaw_and_smile_paths_keep_pinned_margin_and_endpoints(self):
        from lining_approach import choices
        u=np.repeat(np.arange(20.,32.)[:,None],3,1)
        ids=np.arange(u.size).reshape(u.shape)
        mask=(u>23.)&(u<30.)
        a=np.ones((u.size,3))
        arc=a*.4
        for side in (-1,1):
            trials=choices((side,None,ids,u),{'__lining_A':a,'__liningArc_A':arc},mask)
            for change in trials:
                self.assertFalse(change[~mask].any())
                self.assertTrue(change[mask].any())
        np.testing.assert_array_equal(a,1.)
        np.testing.assert_array_equal(arc,.4)

    def test_enamel_overlap_penalizes_a_shift_and_an_extra_crown(self):
        from check_oral_material import outline_overlap,PX
        x=np.tile(np.arange(-32*PX,32*PX)/PX,(5*PX,1))
        y=np.arange(len(x))[:,None]
        seen=(y>=PX)&(y<3*PX)&(abs(x)<26)
        exposed=np.roll(seen,PX,axis=0)|(seen&(x>=14))
        d=outline_overlap(seen,exposed,x)
        self.assertEqual(d['left']['topInsetMm'],1.)
        self.assertEqual(d['left']['bottomInsetMm'],-1.)
        self.assertAlmostEqual(d['left']['iou'],1/3,places=4)
        self.assertGreater(d['right']['excessMm2'],0.)
        self.assertEqual(d['right']['missingMm2'],0.)
        self.assertEqual(d['right']['topMAEMm'],0.)
        self.assertEqual(outline_overlap(seen,seen,x)['row']['iou'],1.)
        self.assertFalse(outline_overlap(~np.ones_like(seen),seen,x))

    def test_lower_enamel_support_needs_a_full_profile_and_a_reliable_group(self):
        from jaw_return import area,aggregate
        image=np.zeros((116,240),'B')
        image[25:53,110:157]=3
        image[47:68,169:207]=3
        image[82:84,109:111]=3
        image[4:21,131:163]=7
        self.assertAlmostEqual(area(image,.1),21.14)
        self.assertIsNone(area(image[:,:185],.1))
        self.assertIsNone(area(image[:20],.1))
        self.assertIsNone(area(image,.0))
        self.assertEqual(aggregate([20.,None,None]),{})
        self.assertEqual(aggregate([40.,4.,None]),{})
        self.assertEqual(aggregate([21.,22.,None]),dict(areaMm2=21.5,spreadMm2=.5,count=2))

    def test_lower_return_pins_both_lip_ends_and_center(self):
        from jaw_return import support
        from base import T,obj
        from lip_rings import BOOTH
        p=100*obj(T/'base.obj')[0]
        w=support(p)
        for ring in BOOTH:
            self.assertLess(float(abs(w[ring[2,[0,12,19]]]).max()),.02)
            self.assertGreater(float(w[ring[2,14:18]].max()),.43)
        self.assertTrue(np.isfinite(w).all())

    def test_sloping_return_cannot_count_skin_as_inner_cheek(self):
        from voice_lining import row_clearance
        rate=8
        y,x=np.mgrid[:80,:130]
        for slope in (0.,1.4,-1.4):
            edge=94.-abs(y-39.)*abs(slope)+(y-39.)*.22*slope
            lip=(x<=edge)&(x>7)&(y>9)&(y<69)
            measure=row_clearance(lip,rate)
            for mm in (1.75,2.25,4.0):
                sky=lip&(x<=edge-mm*rate)
                self.assertAlmostEqual(measure(sky),mm,delta=.125)
            self.assertEqual(measure(np.zeros_like(lip)),8.)
        self.assertIsNone(row_clearance(np.zeros_like(lip),rate))

    def test_profile_lining_stops_at_background_and_needs_consensus(self):
        y,x=np.mgrid[-120:121,0:325]
        cut=203-((y/17.)**2).astype(int)
        patch=(abs(y)<105)&(x>cut-62)&(x<=cut)
        patch[110:135,25:101]=True
        patch[25,251]=True
        self.assertAlmostEqual(visible_lining(patch,.1),6.2)
        self.assertIsNone(visible_lining(patch[:,:170],.1))
        self.assertIsNone(visible_lining(np.zeros_like(patch),.1))
        self.assertFalse(lining_prior([None,6.,None]))
        self.assertEqual(lining_prior([6.,6.2,11.]),dict(widthMm=6.2,spreadMm=.2,count=3))

    def test_a_lining_crossing_a_tooth_is_distinct_from_its_biting_edge(self):
        y,x=np.mgrid[:80,:160]
        enamel=(y<50)&(x>16)&(x<132)
        curtain=(y>=40)&(x>92)
        covered=tooth_cover(enamel,enamel&~curtain,curtain,.1)
        self.assertEqual(covered,dict(coveredMm2=3.9,flatEdgeMm=3.9))
        self.assertEqual(tooth_cover(enamel,enamel,y>=50,.1),dict(coveredMm2=0.,flatEdgeMm=0.))
        self.assertLess(tooth_cover(enamel,enamel&(y<x-81),y>=x-81,.1)['flatEdgeMm'],.4)

    def test_exposure_separates_visible_teeth_from_lining_and_background(self):
        y,x=np.mgrid[-120:121,0:325]
        inside=abs(y)<.48*(280-x)
        teeth=inside&(y<0)
        supported=inside&(y<13)
        rgb=np.full((*y.shape,3),34,dtype='B')
        rgb[teeth]=170
        rgb[~supported]=255
        reading=screen(rgb,inside,teeth,.1,supported)
        self.assertEqual(reading['last']['enamel'][1],170)
        self.assertEqual(reading['last']['tissue'][1],34)
        self.assertGreater(reading['last']['backgroundFraction'],0)
        self.assertLess(reading['last']['aperture'][2],200)
        blank=screen(rgb,inside,teeth,.1,np.zeros_like(inside))
        self.assertEqual(blank['near']['backgroundFraction'],1.)
        self.assertNotIn('tissue',blank['near'])

    def test_is_invariant_to_registration_shift_and_rejects_a_clipped_edge(self):
        y,x=np.mgrid[-48:49,0:188]
        mask=abs(y)<.17*(156-x)
        a=section(mask,.1)
        b=section(np.pad(mask,((13,9),(31,20))),.1)
        np.testing.assert_array_equal(a['gap'],b['gap'])
        np.testing.assert_array_equal(a['rise'],b['rise'])
        self.assertTrue(np.all(np.diff(a['gap'])>=0))
        self.assertIsNone(section(mask[:,:130],.1))
        mask[45:52,112:133]=False
        self.assertIsNone(section(mask,.1))

    def test_only_shared_measurements_propagate(self):
        ref=np.ones((2,len(INSET)))
        examples=[dict(full=dict(profile=ref*f)) for f in (1.,1.1,7.)]
        examples[0]['full']['oblique']=ref
        result=shared(examples)['full']
        self.assertEqual(list(result),['profile'])
        np.testing.assert_allclose(result['profile']['trace'],ref*1.1)
        np.testing.assert_allclose(result['profile']['spread'],ref*.1)

    def test_shared_turn_and_motion_mismatch(self):
        xyz=np.array([[-22.,4.,-15.],[0.,0.,0.],[22.,4.,-15.]]*2)
        d=np.zeros_like(xyz)
        d[3,1]=1.
        data=dict(rest=xyz.ravel(),split=3,deltas={'smile':d.ravel()})
        ends,drift=trace(data,{})
        np.testing.assert_array_equal(ends,xyz[[0,2]])
        self.assertEqual(drift,0.)
        self.assertAlmostEqual(trace(data,{'smile':.2})[1],.2)

    def test_motion_prior_uses_relative_depth_and_rejects_unreliable_span(self):
        def sample(z,dx):
            m=dict(neutral=dict(mouth=dict(width=46.)),stretch=dict(mouth=dict(width=46.+dx)))
            r=dict(cornerDepth=dict(value=dict(full=z-8.,neutral=z)))
            return m,dict(regions=dict(lips=r))
        self.assertFalse(corner_travel([sample(0,5),sample(0,0),sample(0,1)]))
        q=corner_travel([sample(-12,10),sample(-34,13),sample(-18,10)])['full']
        self.assertEqual((q['deltaMm'],q['stretchMm'],q['count']),(-8.,10.,3))

    def test_disconnected_lip_parting_requires_actual_background(self):
        rate=8
        mask=np.zeros((36*rate,24*rate),bool)
        mask[8*rate:22*rate,:7*rate]=True
        mask[16*rate:18*rate,13*rate:14*rate]=True
        self.assertEqual(defects(mask,rate)['islandMm2'],2.)
        p=np.array([[-3,-4,-1],[3,-4,-1],[3,4,-1],[-3,4,-1]],float)
        tri=np.array([[0,1,2],[0,2,3]])
        surface={k:((p+[0.,40.,0.])*.001,tri,{}) for k in ('Face','Mouth','Teeth','Gingiva','Tongue')}
        def area():return background(surface,{},np.zeros(3),1.,np.zeros(3),1,1.,0.,mask)
        self.assertEqual(area(),2.)
        surface['Mouth']=(p*.001,tri,{})
        self.assertEqual(area(),0.)

    def test_chin_recess_connects_to_exterior_before_vertical_clipping(self):
        gap=np.zeros((288,192),bool)
        gap[211:246,70:75]=True
        outline=~gap
        def through():
            return background({},None,None,None,None,1,1.,0.,gap,gap,silhouette=outline)
        self.assertGreater(through(),2.5)
        outline[202:230,:71]=False
        self.assertEqual(through(),0.)
        # A separate enclosed slit remains an error even when it is
        # the largest component inside the measuring window.
        gap[107:115,42:69]=True
        outline[gap]=False
        self.assertEqual(through(),3.375)

    def test_shared_margin_checks_glb_deltas_and_texture_duplicates(self):
        points=np.array([[0,0,0],[1,0,0],[1,1,1],[0,1,0]],float)
        t=np.array([[0,1,2],[0,2,3]])
        split=points[[0,1,2,3,2]]
        delta=np.zeros_like(split)
        meshes=dict(Face=(points,t,{}),Mouth=(split,np.array([[0,1,2],[0,4,3]]),{'jawOpen':delta}))
        self.assertEqual(interface(meshes,1.),dict(vertices=4,splitBoundMm=0.))
        delta[-1,0]=.0004
        self.assertEqual(interface(meshes,1.)['splitBoundMm'],.4)
        split[1,0]+=.01
        with self.assertRaises(ValueError):interface(meshes,1.)

    def test_contact_witness_cannot_reject_a_clear_motion(self):
        from lining_clearance import Clearance
        # A strip crosses the first of two fixed faces. The retained
        # pair must reject that same motion. It must not be used to
        # certify clearance when a different pair crosses instead.
        layer=object.__new__(Clearance)
        layer.margin=.01
        layer.links=np.array([[0,1]])
        v=np.array([[0.,0.,1.],[1.,0.,1.],[0.,1.,1.]])
        layer.base=np.stack([v,v])
        layer.points=np.concatenate([layer.base,layer.base-[0,0,1.],layer.base+[0,0,1.]],1)
        layer.tri=np.arange(9).reshape(3,3)
        layer.faces=layer.tri[:1]
        layer.active=np.arange(3)
        layer.low,layer.high=-5.,5.
        shift=np.zeros_like(layer.base)
        shift[1,:,2]=-1.5
        self.assertTrue(layer.test(shift).any())
        probe=layer.witness(layer.active,np.array([False]))
        self.assertTrue(probe(shift))
        self.assertFalse(probe(.03*shift))
        self.assertFalse(probe(-shift))
        self.assertTrue(layer.test(-shift).any())
        self.assertIsNone(layer.witness(layer.active,np.array([True])))
        rng=np.random.default_rng(413)
        for move in rng.uniform(-1.5,1.5,(48,*shift.shape)):
            self.assertFalse(probe(move) and not layer.test(move).any())

    def test_visible_sky_connected_to_the_open_jaw_is_measured_separately(self):
        aperture=np.zeros((80,120),bool)
        aperture[16:64,:104]=True
        sky=aperture.copy()
        sky[:,76:]=False
        self.assertEqual(defects(sky,8)['islandMm2'],0.)
        self.assertEqual(backing(aperture,sky,8),
                         dict(open=True,nearestMm=3.5,centralMm=3.5,skyMm2=9.,
                              tipMm=2.4,tipAreaMm2=13.6562,tipSkyMm2=0.,
                              upperNotchMm=0.,lowerNotchMm=0.))
        notch=sky.copy()
        notch[55:64,76:88]=True
        self.assertEqual(backing(aperture,notch,8)['lowerNotchMm'],1.5)
        notch[55:64,76:104]=True
        gap=backing(aperture,notch,8)
        self.assertEqual(gap['centralMm'],3.5)
        self.assertGreater(gap['tipSkyMm2'],1.)
        self.assertEqual(backing(aperture,aperture,8)['nearestMm'],0.)
        sky[:]=False
        self.assertEqual(backing(aperture,sky,8)['centralMm'],8.)
        self.assertEqual(backing(sky,sky,8),dict(open=False))

    def test_far_cheek_cannot_substitute_for_a_missing_near_fold(self):
        from check_corners import uncovered,RATE
        # A patch fully covered by a single plane in both profile views.
        # Put the plane between the midline and the corner so a test
        # against a local (rather than anatomical) origin would fail.
        ys,zs=np.array([[-5,-5],[5,-5],[5,5],[-5,5]]).T
        triangles=np.array([[0,1,2],[2,3,0]])
        aperture=np.zeros((34*RATE,28*RATE),bool)
        aperture[15*RATE:19*RATE,12*RATE:16*RATE]=True
        anchor=np.array([.42,-.19,.28])
        for side in (-1,1):
            point=np.array([30.*side,2.,5.])
            v=np.c_[np.full(4,8.*side),ys+2.,zs+5.]
            move=np.tile([-16.*side,0.,0.],(4,1))
            patches={name:(anchor+.001*v,triangles,{'open':.001*move})
                     for name in ('Face','Mouth','Gingiva','Tongue','Teeth')}
            for jaw in (0.,1.):
                whole,near=uncovered(patches,{'open':jaw},anchor,1.,point,side,0.,1.,aperture,profile=True)
                self.assertFalse(whole.any())
                np.testing.assert_array_equal(near,(jaw>0.)&aperture)
            self.assertTrue(aperture.any())

    def test_a_clear_lining_can_still_roll_over_the_lower_lip(self):
        from buccal import crosses_skin
        center=np.array([19.,0.,-13.])
        for rate in (5,8,10):
            skin=np.full((24,36),-6.)
            skin[:,0:9]=-10000.
            placed=skin-1.
            # A return visible through the aperture, a single grazing
            # fragment and depth ties cannot count as a visible patch.
            placed[:,1:8]=1.
            placed[12:22,16]=1.
            placed[1:12,18:28]=skin[1:12,18:28]+.01
            self.assertFalse(crosses_skin(skin,placed,rate,center))
            placed[7:14,12:19]=skin[7:14,12:19]+1.8
            self.assertTrue(crosses_skin(skin,placed,rate,center))
            self.assertFalse(crosses_skin(skin-38.,placed-38.,rate,center))

    def test_missing_data_or_a_single_unbacked_patch_invalidates_proof(self):
        angles=sorted(s*a for s in (-1,1) for a in ANGLES)
        keys=set(POSES)|{k+str(i) for k in TRANSITIONS for i in range(1,25)}
        cell=dict(islandMm2=.2,unbackedMm2=0.,reversalMm=0.,gapMm=[1.]*8,riseMm=[0.]*8,
                  backing=dict(open=True,nearestMm=3.,centralMm=4.,skyMm2=2.,upperNotchMm=0.,lowerNotchMm=.4,
                               tipMm=2.4,tipAreaMm2=9.,tipSkyMm2=0.))
        cell['nearSide']=cell['backing'].copy()
        rows={k:{str(a):dict(cell) for a in angles} for k in keys}
        doc=dict(maxSplitMm=0.,failures=[],yawDegrees=angles,insetsMm=INSET.tolist(),
                 seam=dict(vertices=76,splitBoundMm=0.),
                 samples=len(angles)*len(keys),byPose=rows)
        self.assertTrue(valid_corners(doc))
        from corner_check import complete_corners
        fault=rows['fit.full']['90']
        prior_fault=fault.copy()
        fault.update(islandMm2=.75,unbackedMm2=.25)
        self.assertFalse(complete_corners(doc))
        doc['failures'].append(dict(pose='fit.full',yaw=90,unbackedMm2=.25))
        self.assertTrue(complete_corners(doc))
        self.assertFalse(valid_corners(doc))
        rows['fit.full']['90']=prior_fault
        doc['failures'].clear()
        inspected=dict(steps=53,mode='unchanged',controls={},flagged=0)
        self.assertTrue(valid_lining(inspected,doc))
        self.assertFalse(valid_lining({**inspected,'mode':'fitted'},doc))
        from corner_check import lining_problem,support_problem
        self.assertIsNone(support_problem(doc))
        saved=rows['fit.stretch']['-90']['nearSide']
        rows['fit.stretch']['-90']['nearSide']={**saved,'tipSkyMm2':1.}
        self.assertIn('fit.stretch -90 degrees nearSide leaves 1.000',lining_problem(inspected,doc))
        self.assertEqual(lining_problem(inspected,doc),support_problem(doc))
        rows['fit.stretch']['-90']['nearSide']=saved
        prior=rows['opening.24']['-90']['backing']
        rows['opening.24']['-90']['backing']={**prior,'centralMm':.5}
        self.assertFalse(valid_lining(inspected,doc))
        rows['opening.24']['-90']['backing']=prior
        for key in [*(f'opening.{i}' for i in range(9,25)),
                    *(f'smileVowel.{i}' for i in range(17,25))]:
            rows[key]['-90']['nearSide']={**prior,'tipSkyMm2':.46}
            self.assertIn(key+' -90',lining_problem(inspected,doc))
            rows[key]['-90']['nearSide']=prior
        for key in ('fit.laugh','fit.stretch','opening.24','fit.jaw','fit.full',
                    'fit.A','fit.E','fit.surprise','opening.9','opening.18','smileVowel.17'):
            for side in ('90','-90'):
                for field in ('backing','nearSide'):
                    for bad in ({'centralMm':.5},{'tipSkyMm2':1.4},{'tipMm':.5},{'tipAreaMm2':0.}):
                        rows[key][side][field]={**prior,**bad}
                        self.assertFalse(valid_lining(inspected,doc))
                    rows[key][side][field]=prior
        self.assertFalse(valid_corners({**doc,'seam':{**doc['seam'],'splitBoundMm':.003}}))
        for field,bad in (('vertices',75),('splitBoundMm',.1)):
            self.assertFalse(valid_corners({**doc,'seam':{**doc['seam'],field:bad}}))
        hidden=rows['fit.jaw']['-90'].pop('backing')
        self.assertFalse(valid_corners(doc))
        rows['fit.jaw']['-90']['backing']=hidden
        for key,bad in [('gapMm',[np.nan]*8),('riseMm',None),('islandMm2',None),
                        ('reversalMm',-1),('unbackedMm2',.01),('unbackedMm2',None)]:
            row=rows['fit.full']['-90']
            row[key]=bad
            self.assertFalse(valid_corners(doc),key)
            row[key]=cell[key]
        late=rows['speech68'].pop('-88')
        self.assertFalse(valid_corners(doc))
        rows['speech68']['-88']=late
        rows['laugh.16'].pop('74')
        self.assertFalse(valid_corners(doc))


class ContactResponse(unittest.TestCase):
    def test_require_visible_closed_contact(self):
        x=np.linspace(-18.5,18.5,161)
        s=dict(x=x,weight=np.ones_like(x),contrast=np.where(abs(x)<9.,.52,.68))
        m=dict(left=-25.,right=25.,seam=s,aperture=.1)
        self.assertEqual(contact_contrast(m),[.52,.68,25.])
        self.assertIsNone(contact_contrast(dict(m,aperture=7.)))
        self.assertIsNone(contact_contrast({}))
        s['weight'][abs(x)<11]=0.
        self.assertIsNone(contact_contrast(m))

    def test_contact_contrast_is_local_and_invariant_to_exposure(self):
        x,y=np.meshgrid(np.linspace(-32.,32.,577),np.linspace(8.,-8.,145))
        rgb=np.repeat(np.where(abs(y)<.35,40.,120.)[:,:,None],3,axis=2)
        results={}
        m=dict(left=-25.,right=25.,lips=np.zeros((4,41)),seam={},aperture=.03,width=50.)
        contact(results,[rgb,np.roll(.5*rgb,7,axis=0)],m,x,y)
        self.assertEqual(len(results),3)
        for sample in results.values():
            self.assertAlmostEqual(sample['ref']['contrast'],sample['web']['contrast'],places=3)

    def test_margin_lift_is_bounded_and_idempotent(self):
        lip=np.tile(np.array([8.,5.2,-4.,-7.])[:,None],41)
        m=dict(lips=lip.tolist())
        pair=dict(upperMargin=dict(liftMm=[4.]*41))
        lift_margin(m,pair)
        self.assertAlmostEqual(m['aperture'],10.4)
        self.assertGreater(m['lips'][0][20]-m['lips'][1][20],1.6)
        saved=m['lips']
        lift_margin(m,pair)
        self.assertEqual(saved,m['lips'])

    def test_fitted_crown_conserves_budget_and_winding(self):
        for size in (9,12,14):
            for side in (-1,1):
                for index in (3,4,5,6):
                    p=posterior_profile(size,index,side,.28)
                    self.assertEqual(p.shape,(size,2))
                    np.testing.assert_allclose(np.ptp(p,0),1.)
                    self.assertLessEqual(np.max(abs(p)),.5001)
                    self.assertGreater(np.linalg.det(np.stack([p,np.roll(p,-1,axis=0)],1)).min(),0.)

    def test_far_cheek_is_measured_independently_on_both_sides(self):
        f=SimpleNamespace(eye_y=0.,eye_z=0.)
        points=np.array([[5.,0.,0.],[-7.,0.,0.],[-65.,-9.,0.]])
        tooth=SimpleNamespace(v=points*.01,shapes={'jawOpen':np.array([[0,0,0],[0,0,0],[0,-1.,0]])})
        limits=[arch_limit(f,tooth,np.array([0.]),np.array([sign,0.,0.]),3.)[0] for sign in (-1.,1.)]
        np.testing.assert_allclose(limits,[8.,10.])


class InnerCheek(unittest.TestCase):
    def test_contact_patches_follow_vertices_across_blends(self):
        from lining_reserve import patches
        faces=np.array([[0,1,2],[5,6,7],[2,8,9],[3,4,5],[0,2,9]])
        tight=np.zeros((3,5),bool)
        tight[0,0]=tight[1,2]=tight[1,1]=tight[2,3]=True
        self.assertEqual([np.flatnonzero(c).tolist() for c in patches(faces,tight)],[[0,2],[1,3]])
        self.assertEqual(list(patches(faces,np.zeros_like(tight))),[])

    def test_contact_reserve_stays_on_interpolated_samples(self):
        from lining_reserve import full_band
        from buccal import FRACTIONS
        edges=np.arange(16).reshape(4,-1)+90
        start=np.array([19.,20.,20.,21.])[:,None]
        at=start+np.array([.5,-.5,0.,.5])[:,None]*FRACTIONS
        nodes,u=full_band(edges[:,:-1],at[:,:-1])
        np.testing.assert_array_equal(nodes,edges)
        np.testing.assert_allclose(u,at,atol=1.e-10)
        with self.assertRaises(ValueError):full_band(edges[:,2::-1],at[:,2::-1])

    def test_earlier_intersection_must_be_separated_along_whole_sweep(self):
        from lining_reserve import check
        # A cuspal triangle sweeps through the inside of a flat strip.
        # Neither endpoint touches it. Moving a small distance in the
        # wrong direction keeps the existing collision and must fail.
        p=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        cusp=p*.3+[.05,.05,-.1]
        tri=np.array([[0,1,2]])
        outside=p+6.
        shapes={'pose':np.zeros_like(p)}
        data={k:(outside,tri,{}) for k in ('Gingiva','Tongue','Face')}
        data.update(Mouth=(p,tri,shapes),Teeth=(cusp,tri,{'turn':np.tile([0.,0.,.2],(3,1))}))
        weights=[dict(pose=1.,turn=turn) for turn in (0.,1.)]
        proposals=[np.tile([0.,0.,d],(1,3,1)) for d in (.02,.12,.17)]
        result=check(data,weights,np.array([[0,1]]),tri[0],tri,np.ones_like(tri),tri,'pose',proposals)
        self.assertEqual(len(result),1)
        np.testing.assert_allclose(result[0],proposals[-1])

    def test_only_isolated_grazes_can_be_released(self):
        from lining_reserve import isolated,driver
        t=np.array([[0,1,2],[2,3,4],[4,5,6],[7,8,9],[9,10,11]])
        near=np.zeros((3,5),bool)
        near[0,[0,1]]=True
        near[1,[2,3]]=True
        contact=np.zeros_like(near)
        contact[0,0]=True
        np.testing.assert_array_equal(isolated(t,near,contact),[False,False,False,True,False])
        self.assertFalse(isolated(t,near,near).any())
        self.assertFalse(isolated(t,contact,contact).any())
        frames=[dict(blend=.4,other=1.,pose=.9),dict(pose=.6,blend=.3)]
        self.assertEqual(driver(frames,{'blend','other','pose'}),'pose')
        self.assertIsNone(driver(frames,{'other','blend'}))
        self.assertIsNone(driver(frames,set()))

    def test_vowel_handoff_needs_overlapping_motions(self):
        from lining_exchange import taper
        u=np.tile(np.arange(20.,36.)[:,None],(1,3))
        exposure=lambda k:np.repeat(np.exp(-((u-k)/2)**2)[...,None],3,2)
        a,e=exposure(25.),exposure(31.)
        fades=list(taper(u,a,e))
        self.assertTrue(fades)
        for fade in fades:
            self.assertTrue((fade[0]==1.).all())
            self.assertTrue((fade[-1]==0.).all())
            self.assertTrue((np.diff(fade,axis=0)<=0.).all())
        self.assertFalse(list(taper(u,a,np.zeros_like(e))))
        self.assertFalse(list(taper(u,a*(u<28)[...,None],e*(u>28)[...,None])))
        self.assertFalse(list(taper(u,e,e)))

    def test_compressed_turn_keeps_the_centre_border_and_open_side_fixed(self):
        from side_seal import opposed,pressure
        top=np.arange(8*21).reshape(8,21)
        bot=np.arange(8*21,2*8*21).reshape(8,21)
        p=np.zeros((top.size+bot.size,3))
        p[top,2]=p[bot,2]=np.minimum(np.arange(21),np.arange(20,-1,-1))
        depth=np.arange(-4.,14.,1/24.)
        for side in (-1,1):
            strips=opposed((top,bot),side)
            delta=pressure(p,strips,depth,np.full(len(depth),.52),.61,1.21)
            self.assertFalse(delta[:,[0,2]].any())
            for idx,sign in zip(strips,(-1.,1.)):
                self.assertFalse(delta[idx[[0,-1]]].any())
                self.assertFalse(delta[idx[:,[0,-1]]].any())
                self.assertGreater((delta[idx,1]*sign).max(),.16)
                self.assertGreaterEqual((delta[idx,1]*sign).min(),0.)
            self.assertFalse(delta[np.stack(opposed((top,bot),-side))].any())
            self.assertFalse(delta[np.stack((top,bot))[:,:,10]].any())
            self.assertFalse(pressure(p,strips,depth,depth*0.,.61,1.21).any())

    def test_speech_batches_keep_disjoint_edges_and_all_frame_pairs(self):
        from unittest.mock import patch
        from voice_lining import batches
        from lining_clearance import intervals
        from collections import Counter
        rng=np.random.default_rng(42)
        frames=[dict(index=i,__lining_A=v) for i,v in enumerate(rng.uniform(size=1201))]
        links=np.arange(1200).reshape(-1,2)
        links=np.vstack((links,links[42:345,::-1],[[1199,1200]]))
        names=[('full.A',i) for i in range(len(links))]
        choice=[661,6,0,660,6,541]
        selected,edges=intervals(frames,links,choice)
        self.assertEqual([[selected[i]['index'] for i in e] for e in edges],links[choice].tolist())
        with patch('voice_lining.active_paths',return_value=(frames,links,names)):
            restored=[]
            for bank,edges in batches(53):
                self.assertLessEqual(len(edges),310)
                restored.extend(tuple(bank[i]['index'] for i in e) for e in edges)
            self.assertEqual(Counter(restored),Counter(map(tuple,links)))

    def test_final_vowel_rise_is_checked_at_intermediate_frames(self):
        from voice_lining import Sweep
        checked=[]
        def contacts(move):
            self.assertFalse(move[:,[0,2]].any())
            checked.append(move[:,1,1].copy())
            return np.array([[False,True],[move[1,1,1]>.62,False]])
        guard=SimpleNamespace(base=np.zeros((3,3,3)),test=contacts,
                              links=np.array([[0,1],[1,2]]),
                              interval=lambda *_:SimpleNamespace(witness=lambda *_:None))
        weights=np.array([[0.,0.,0.],[.6,.37,.36],[1.,0.,.01]])
        check=Sweep([(guard,weights,np.array([False,True]))],np.array([[1]]))
        d=np.zeros((3,1,1,3))
        d[:,0,0,1]=[.45,.21,1.]
        self.assertTrue(check.accepts(d[:2]))
        self.assertFalse(check.accepts(d))
        d[2]*=.5
        self.assertTrue(check.accepts(d))
        np.testing.assert_allclose(checked[-1],weights@d[:,0,0,1])

    def test_endpoint_recovery_rechecks_both_poses_and_their_blend(self):
        from lining_refinement import recover
        nodes=np.array([[0]])
        rail=(-1,None,nodes,np.zeros((1,1)))
        poses=[{'__lining_jaw':1.},{'__lining_jaw':.5,'__lining_hinge':.5},{'__lining_hinge':1.}]
        tried=[]
        def collides(offset):
            tried.append(offset[:,0,0].copy())
            return (offset[:,0,0]>.7)[:,None]
        guard=SimpleNamespace(base=np.zeros((3,1,3)),test=collides)
        a=np.array([[[1.,0.,0.]]])
        b=a*.6
        batches=[[(1.,v,np.zeros_like(v))] for v in (a,b)]
        result=recover(guard,poses,batches,rail,np.array([False]),('jaw','hinge'))
        np.testing.assert_allclose(tried,[[1.,1.,1.],[.6,.6,.6]])
        np.testing.assert_array_equal(result[[0,2]],[b,b])

    def test_second_adjustment_must_clear_the_first_between_endpoints(self):
        from lining_refinement import steer,coefficients
        nodes=np.array([[0]])
        keys=('laugh','stretch')
        poses=[{'__lining_laugh':1.},{'__lining_laugh':.5,'__lining_stretch':.5,
                '__liningArc_laugh':.8,'__liningArc_stretch':.8},{'__lining_stretch':1.}]
        checked=[]
        def collides(offset):
            checked.append(offset[:,0,0].copy())
            return np.array([[offset[1,0,0]>.75]])
        guard=SimpleNamespace(base=np.zeros((3,1,3)),test=collides,links=np.array([[0,1]]),
                              interval=lambda *_:SimpleNamespace(witness=lambda *_:None))
        seed=np.zeros((4,1,1,3))
        trials=[[(1.,np.array([[[v,0.,0.]]]),seed[1]),(0.,seed[0],seed[1])] for v in (2.,.9)]
        result=steer(guard,poses,trials,nodes,np.array([False]),keys,seed)
        offsets=coefficients(poses,keys)@result[:,0,0,0]
        np.testing.assert_allclose(offsets[[0,2]],[2.,.9])
        self.assertLessEqual(offsets[1],.75)
        self.assertGreater(checked[0][1],.75)
        self.assertTrue(any(row[1]>.75 and row[2]>.5 for row in checked))
        np.testing.assert_allclose(checked[-1],offsets)
        self.assertFalse(seed.any())

    def test_solver_can_request_extra_separation_without_changing_export_checks(self):
        from swept import contacts
        t=np.arange(6).reshape(2,3)
        a=np.array([[0,0,0],[1,0,0],[0,2,0]],float)
        q=np.stack([np.vstack([a,a+[0,0,z]]) for z in (.015,.012)])
        segments=np.array([[0,1],[1,0]])
        for split in (0,1):
            self.assertFalse(contacts(q,t,segments,split).any())
            self.assertFalse(contacts(q,t,segments,split,.011).any())
            self.assertTrue(contacts(q,t,segments,split,.014).all())
            self.assertTrue(contacts(q,t[::-1],segments,split,.014).all())
            self.assertTrue(contacts(q*20,t,segments,split,.28).all())
        for value in (np.nan,-.5,np.inf):
            with self.assertRaises(ValueError):contacts(q,t,segments,margin=value)

    def test_strip_preserves_area_winding_seams_and_linear_morphs(self):
        from buccal import bands,extend,FRACTIONS
        p=np.array([[0,0,0],[1,0,0],[1,1,1],[0,1,.25]],float)
        f=np.array([[0,1,2],[0,2,3]])
        marker=np.array([True,True,False,False])
        tri,edges=bands(f,marker[f],len(p))
        self.assertEqual(len(edges),3)  # shared diagonal is only cut once
        self.assertTrue(marker[edges[:,0]].all())
        self.assertFalse(marker[edges[:,1]].any())
        self.assertEqual(len(tri),len(f)*(2*len(FRACTIONS)+1))
        rng=np.random.default_rng(16)
        d=rng.normal(size=p.shape)*.18
        for amount in (0.,.37,1.):
            moved=p+amount*d
            new=extend(p,edges)+amount*extend(d,edges)
            np.testing.assert_allclose(new,extend(moved,edges),atol=1.e-14)
            def area(points,cells):
                a,b,c=points[cells].transpose(1,0,2)
                return np.cross(b-a,c-a)
            orig=area(moved,f)
            pieces=area(new,tri).reshape(len(f),-1,3)
            np.testing.assert_allclose(pieces.sum(1),orig,atol=1.e-14)
            self.assertTrue(((pieces*orig[:,None]).sum(2)>0).all())

    def test_motion_disagreement_at_a_texture_split_is_an_error(self):
        from lining_clearance import welded
        v=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,0]],float)
        f=np.array([[0,1,2],[4,2,3]])
        d=np.zeros_like(v)
        points,faces,shapes=welded((v,f,{'jawOpen':d}))
        self.assertEqual(len(points),4)
        np.testing.assert_array_equal(points[faces],v[f])
        d[-1,0]=.0001
        with self.assertRaises(ValueError):welded((v,f,{'jawOpen':d}))

    def test_large_partition_matches_exhaustive_pairs_on_disjoint_intervals(self):
        from swept import contacts
        rng=np.random.default_rng(451)
        count=145
        split=13
        t=np.arange(count*3).reshape(-1,3)
        p=rng.uniform(-6.,6.,(count,1,3))+rng.normal(0.,.72,(count,3,3))
        poses=p[None]+rng.normal(0.,.5,(5,count,1,3))
        poses[4]=poses[2,::-1]
        q=poses.reshape(5,-1,3)
        segments=np.array([[3,4],[4,0],[1,2],[2,2]])
        direct=np.zeros((len(segments),count),bool)
        for i in range(split):
            for j in range(split,count):
                direct[:,[i,j]]|=contacts(q,t[[i,j]],segments)
        self.assertTrue(direct.any())
        self.assertFalse(direct.all())
        np.testing.assert_array_equal(contacts(q,t,segments,split),direct)
        # Reversing the partition exercises runs where the large group
        # precedes the moving strip after the broad phase sort.
        order=np.r_[split:count,:split]
        np.testing.assert_array_equal(contacts(q,t[order],segments,count-split),direct[:,order])

    def test_lateral_review_rejects_stale_frames_and_unobserved_targets(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from review import TURN_ANGLES,TURN_POSES,mouth_evidence,write
        from capture_set import digest
        with TemporaryDirectory() as name,patch('review.grid'):
            root=Path(name)
            folder=root/'corners'
            folder.mkdir()
            index=folder/'test.json'
            stamp=folder/'exposure.json'
            poses={}
            views={}
            for pose in TURN_POSES:
                frames=[]
                for angle in TURN_ANGLES:
                    path=folder/f'test-{pose}-{angle}.png'
                    path.write_bytes(path.name.encode())
                    frames.append(dict(file=path.name,yaw=angle,sha256=digest(path)))
                    tag=exposure_tag(pose,angle)
                    views[tag]=dict(frame=digest(path),yaw=angle,pose=pose,ref=None,web={})
                poses[pose]=dict(source='prior',frames=frames)
            write(index,dict(subject='test',poses=poses,mesh='fixed',mode='Beauty'))
            exposure=dict(subject='test',mesh='fixed',sequence=digest(index),views=views)
            write(stamp,{'test':exposure})
            def check():return mouth_evidence(root,'test','fixed')
            self.assertEqual(check(),index)
            self.assertIsNone(mouth_evidence(root,'test','old'))
            views['full.profile']['ref']={'tip':10}
            write(stamp,{'test':exposure})
            self.assertIsNone(check())
            views['full.profile']['ref']=None
            held=views.pop('stretch.turn.opposite')
            write(stamp,{'test':exposure})
            self.assertIsNone(check())
            views['stretch.turn.opposite']=held
            write(stamp,{'test':exposure})
            self.assertEqual(check(),index)
            index.write_text(index.read_text()+' ')
            self.assertIsNone(check())
            exposure['sequence']=digest(index)
            write(stamp,{'test':exposure})
            (folder/'test-smile.7--75.png').write_bytes(b'stale')
            self.assertIsNone(check())
