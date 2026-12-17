"""Cross-subject constraints on automatic groom and photographic fits."""
from pathlib import Path
from types import SimpleNamespace
import sys,tempfile,unittest
from unittest.mock import patch
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'pipeline'),str(ROOT/'scripts')]
from compact_fit import jaw_targets,support_arc
from enamel import gum_sample
from hair_cards import coverage_order
from hair_infill import select,spread
from hair_transmission import scores
from motion_prior import jaw_prior,smile_arc,tongue_prior
from observations import UP,LO,LAB,BASE,sparse_opening
from portrait_anchor import compare,LEFT,RIGHT
from reflectance import brow_response
from stretch_enamel import borders,transition,curve_estimate,response,paired


class IncisorEvidence(unittest.TestCase):
    def test_three_contact_registration_does_not_move_molars_or_lower_row(self):
        from dentition import Arch
        cfg={'age':.35,'dentition':{'midline':.04}}
        fit=SimpleNamespace(cfg=cfg,dental_origin=np.zeros(3))
        arc=np.array([0.,-7.,7.,-23.,23.,-30.,30.])
        def place(lower):return Arch(fit,lower).place(arc,arc*0,arc*0)
        upper=place(False)
        lower=place(True)
        cfg['dentition']['upperMidline']=-.74
        np.testing.assert_array_equal(place(True),lower)
        np.testing.assert_array_equal(place(False)[3:],upper[3:])
        np.testing.assert_allclose((place(False)-upper)[:3,0],-.78)

    def test_require_independent_contact_contrast_at_both_sides_and_centre(self):
        from stretch_enamel import contact_agreement
        x=np.array([-19.,-13.,-8.8,-.4,8.2,13.,19.])
        bounds=np.array([-8.5,8.])
        data=dict(x=x,strength=[.08]*7,confidence=.64)
        self.assertEqual(contact_agreement(bounds,data)['xMm'],x[2:5].tolist())
        for side in range(2,5):
            dark=list(data['strength'])
            dark[side]=.012
            self.assertIsNone(contact_agreement(bounds,dict(data,strength=dark)))
        self.assertIsNone(contact_agreement(bounds+1.6,data))
        self.assertIsNone(contact_agreement(bounds,dict(data,confidence=.32)))
        self.assertIsNone(contact_agreement(bounds,dict(data,x=x*.6)))

    def test_extension_needs_two_short_crowns_with_broad_coverage(self):
        from occlusal import paired_exposure
        x=np.linspace(-10.,10.,301)
        ids=np.where(x<0,0,7)
        valid=abs(x)<8.7
        def fit(a,b,confidence=.84):
            axis=np.arange(-8.,8.1,.625)
            sampled=np.c_[axis,np.where(axis<0,a,b),np.zeros_like(axis)]
            return paired_exposure(dict(confidence=confidence,crowns=sampled),x,ids,valid,x*0+8.)
        accepted=fit(8.76,8.96)
        self.assertGreater(accepted[0],.44)
        self.assertEqual(accepted[0],accepted[7])
        self.assertEqual(np.count_nonzero(accepted),2)
        for bad in ((8.76,7.99),(8.76,9.78),(8.1,8.14),(8.76,8.96,.3),(7.,7.)):
            self.assertFalse(fit(*bad).any())
        valid[x>1.3]=False
        self.assertFalse(fit(8.76,8.96).any())

    def test_incisor_fit_bounds_single_view_and_respects_the_mouth_origin(self):
        from compact_fit import register_incisors
        def run(origin,confidence=.9):
            teeth=dict(midline=dict(value=.06,sources=['template']),
                       upperSize=dict(value=[[8.,6.,7.,6.,7.,8.,9.],[8.]*7],sources=['template']))
            spec=dict(oralOriginMm=[origin,0.,0.],regions=dict(teeth=teeth),
                      pairedEnamel=dict(confidence=confidence,centralPair=dict(xMm=[-7.9,.8,9.5])))
            register_incisors(spec)
            return teeth
        r=run(.4)
        self.assertTrue(.06<r['upperMidline']['value']<.4)
        self.assertEqual(r['midline']['value'],.06)
        self.assertTrue(8.<r['upperSize']['value'][0][0]<8.6)
        self.assertLess(r['upperMidline']['confidence'],.45)
        self.assertIn('stretch',r['upperSize']['sources'])
        self.assertNotIn('upperMidline',run(-2.))
        self.assertNotIn('upperMidline',run(.4,.13))


class HairCoverage(unittest.TestCase):
    def locks(self,n=12):
        points=np.zeros((n,31,3))
        points[:,:,1]=np.linspace(10,-127,31)
        points[:,:,0]=np.linspace(-53,53,n)[:,None]
        return SimpleNamespace(points=points,fine=np.zeros(n,bool),observed=np.zeros(n,int),
                               release=np.zeros(n))

    def test_infill_protects_traces_flyaways_and_roots(self):
        g=self.locks()
        g.fine[0]=True
        g.release[1]=.5
        g.observed[2]=6
        g.points[3]=g.points[3,::-1].copy()
        ids=np.repeat(np.arange(len(g.points)),47)
        pairs=select(g,64.,ids,2004)
        np.testing.assert_array_equal(pairs,select(g,64.,ids,2004))
        np.testing.assert_array_equal(pairs[ids<4,1],0.)
        self.assertTrue(np.all(pairs[pairs[:,1]>0,0]>=4))
        self.assertGreater((pairs[:,1]>0).sum(),105)
        p=g.points[ids].copy()
        spread(p,g,pairs,np.tile(np.linspace(0,1,31),(len(p),1)),64.)
        np.testing.assert_allclose(p[:,0],g.points[ids,0])
        self.assertLessEqual(np.linalg.norm(p-g.points[ids],axis=2).max(),.158*64.+1e-8)
        self.assertIsNone(select(self.locks(2),65.,np.array([0]),0))

    def test_reduced_levels_cover_more_than_the_strongest_traces(self):
        g=self.locks(240)
        g.observed[:74]=4
        g.fine[-38:]=True
        permutation=np.arange(len(g.points))
        order=coverage_order(g,permutation,64.,137)
        self.assertEqual(set(order),set(permutation))
        np.testing.assert_array_equal(order,coverage_order(g,permutation,64.,137))
        # The coarse subset is a prefix of the same intermediate order.
        for n in (56,137):
            take=order[:n]
            x=g.points[take,0,0]
            self.assertGreater(np.ptp(x),92.)
            self.assertGreater(sum(g.observed[take]>0),.21*n)
            self.assertGreater(g.fine[take].sum(),.10*n)
            self.assertGreater((~g.fine[take]&(g.observed[take]==0)).sum(),.37*n)
        np.testing.assert_array_equal(coverage_order(g,permutation,64.,240),permutation)

    def test_missing_locks_count_in_target(self):
        from hair_similarity import SIZE
        shape=(SIZE,SIZE)
        y,x=np.ogrid[:SIZE,:SIZE]
        target=(abs(x-SIZE*.5)<SIZE*.39)&(abs(y-SIZE*.5)<SIZE*.36)
        bare=np.broadcast_to(abs(x-SIZE*.5)<SIZE*.13,shape).astype('f')
        visibility=np.where(x<SIZE*.5,.92,.28).astype('f')*target
        identity=np.array([[1.,0.,0.],[0.,1.,0.]],'f')
        data=scores(np.maximum(bare,visibility),bare,identity,target,target)
        self.assertAlmostEqual(data['left']['transmission'],.08,places=4)
        self.assertAlmostEqual(data['right']['transmission'],.72,places=4)
        self.assertAlmostEqual(data['right']['thin'],1.)
        with self.assertRaises(ValueError):scores(visibility,bare[1:])

    def test_density_changes_only_free_hanging_bulk_and_keeps_roots(self):
        from hair_infill import shelter
        rng=np.random.default_rng(349)
        p=np.zeros((182,55,3))
        p[:,:,0]=rng.choice([68.,88.],(len(p),1))+rng.normal(0.,2.,(len(p),1))
        p[:,:,1]=np.linspace(39.,-79.,55)
        p[:,:,2]=rng.uniform(-53.,-37.,(len(p),1))
        # A small central opening surrounded by locks above and below.
        p[:,:,0]+=(78.-p[:,:,0])*np.clip(abs(p[:,:,1]+23.)/21.-.7,0.,1.)
        p[:10]+=rng.normal(0.,.04,p[:10].shape)
        p[19:24]=p[19:24,:1]
        k=np.arange(len(p))
        def solve():
            trial=p.copy()
            shelter(trial,64.,k<10,(k>=10)&(k<19),k%2==0,328,{})
            return trial
        done=solve()
        np.testing.assert_array_equal(done,solve())
        np.testing.assert_array_equal(done[:24],p[:24])
        np.testing.assert_array_equal(done[:,0],p[:,0])
        peak=np.linalg.norm(p-done,axis=2).max()
        self.assertGreater(peak,.18)
        self.assertLessEqual(peak,.268*64.+1.e-6)

    def test_isolated_window_at_oblique_angle_does_not_count_skin_or_outline(self):
        y,x=np.ogrid[:448,:448]
        bare=np.zeros((448,448),'f')
        hair=((abs(x-189)<90)&(abs(y-251)<126)).astype('f')
        self.assertIsNone(scores(hair,bare)['pocket'])
        gap=(x-127)**2+(y-173)**2<=6**2
        hair[gap]=.14
        result=scores(hair,bare)
        self.assertLess(result['interior']['transmission'],.01)
        self.assertGreater(result['pocket']['difference'],.79)
        self.assertEqual(result['pocket']['centerPx'],[127,173])
        bare[gap]=1.
        self.assertIsNone(scores(np.maximum(hair,bare),bare)['pocket'])


class MouthEvidence(unittest.TestCase):
    def test_shader_rows_must_match_the_actual_mobile_arch(self):
        from audit import dental_rows
        upper=np.array([[.2,.3],[.21,.48],[.5,.51],[.6,.68]])
        jaw=np.array([[0,0,0],[0,0,0],[0,-.017,0],[0,-.018,0]])
        for surface in ('Teeth','Gingiva'):
            dental_rows(surface,upper,jaw)
            with self.assertRaises(ValueError):dental_rows(surface,1.-upper,jaw)
            with self.assertRaises(ValueError):dental_rows(surface,upper,jaw*0.)

    def test_shaded_tongue_requires_red_tissue_on_both_sides(self):
        from oral_light import tongue_shade
        rows=[[x,1.,-5.] for x in range(-18,19)]
        mouth=dict(aperture=14.,pairedEnamel={'blade':{'rows':rows}})
        record=dict(mouth=mouth,source='stretch.png')
        fit=SimpleNamespace(studies={'stretch':record})
        def image(f,rec,x,y):
            rgb=np.ones((len(y),len(x),3))*[140.,89.,80.]
            rgb[:,x<-10.]*=.5
            rgb[:,x>10.]*=1.2
            return rgb
        with patch('crown_study.face_patch',side_effect=image):
            self.assertEqual(tongue_shade(fit),[.5,1.2,1.,1.])
            mouth['regions']={'tongue':rows[11:]}
            self.assertIsNone(tongue_shade(fit))
        mouth['regions']={'tongue':rows}
        with patch('crown_study.face_patch',side_effect=lambda f,r,x,y:np.full((len(y),len(x),3),95)):
            self.assertIsNone(tongue_shade(fit))

    def test_posterior_height_cancels_camera_tilt_and_rejects_a_single_side(self):
        from occlusal import lower_exposure
        x=np.arange(-22.,22.1,.625)
        tilt=x*.041
        data=np.c_[x,tilt+2.6,tilt]
        ids=np.where(x<0,14,21)+6*(abs(x)>15.)
        valid=np.ones(len(x),bool)
        pair={'confidence':.87,'lowerBorders':data.tolist()}
        obs=dict(pairedEnamel=pair,left=-32.,right=32.,lips=np.zeros((4,41)))
        def solve(delta):
            return lower_exposure(obs,data,x,ids,valid,delta+tilt)
        self.assertIsNone(solve(0.))
        self.assertIsNone(solve(np.where(x>16,-1.7,0.)))
        both=np.where(abs(x)>16.,-1.6,0.)
        self.assertEqual(solve(both)['deltaMm'],[-1.6,-1.6])
        valid[x<-15]=False
        self.assertIsNone(solve(both))
        valid[:]=True
        self.assertIsNone(solve(-both))
        pair['lowerBorders']=data[x>-15].tolist()
        self.assertIsNone(solve(both))
        pair['lowerBorders']=[]
        self.assertIsNone(solve(both))

    def test_lower_margin_protects_corners_and_needs_bilateral_depression(self):
        from stretch_enamel import lower_margin,lift_margin
        profiles=np.repeat(np.array([[13.],[9.],[-7.],[-12.]]),41,axis=1)
        obs=dict(lips=profiles.tolist(),left=-30.,right=30.,width=60.,confidence=.38)
        x=np.arange(-21.,21.,.625)
        rows=np.c_[x,x*0.-5.2,x*0.-8.1]
        self.assertIsNone(lower_margin(obs,rows[x>0]))
        self.assertIsNone(lower_margin(obs,rows+[0.,1.1,1.1]))
        pair=dict(lowerMargin=lower_margin(obs,rows))
        lift_margin(obs,pair)
        self.assertAlmostEqual(obs['marginDropMm'],.979,places=3)
        np.testing.assert_array_equal(np.array(obs['lips'])[:,[0,-1]],profiles[:,[0,-1]])
        self.assertEqual(obs['confidence'],.38)
        first=obs['aperture']
        lift_margin(obs,pair)
        self.assertEqual(first,obs['aperture'])

    def test_bilateral_enamel_boundaries(self):
        y=np.arange(4.,-4.,-.085)
        rgb=np.full((len(y),12,3),[102,58,51],float)
        rgb[y<0.]=[224,203,177]
        self.assertLess(abs(transition(rgb,y,.52,1.)),.24)
        self.assertIsNone(transition(rgb,y,.4,-1.))
        rgb[:,:6]=0.
        self.assertIsNone(transition(rgb,y,.38,1.))

    def test_no_fake_row_on_an_empty_or_unpaired_study(self):
        labels=np.zeros((320,569),'B')
        labels[50:130]=1
        self.assertIsNone(borders(labels))
        labels[202:226]=6
        self.assertIsNotNone(borders(labels))
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)
            fit=SimpleNamespace(d=folder)
            self.assertIsNone(paired(fit,{},None))
            Image.fromarray(labels).save(folder/'mouth-mask.png')
            self.assertIsNone(paired(fit,dict(mouth=dict(aperture=4.)),None))

    def test_curve_requires_two_credible_flanks(self):
        priors=dict(upperCurve=dict(value=[.018,.030,14.]),lowerCurve=dict(value=[.021,.034,12.]))
        rows=[[x,8.,2.] for x in np.linspace(-23,23,71)]
        def fit(data,confidence=.84):
            return curve_estimate(dict(confidence=confidence,edges=dict(maxilla=data)),priors)
        self.assertFalse(fit(rows,.31))
        self.assertFalse(fit(rows[20:]))
        self.assertFalse(fit(rows[:57]+rows[67:]))
        a=fit(rows)
        self.assertEqual(a['upperCurve'][0],.018)
        self.assertEqual(a['lowerCurve'][2],12.)
        self.assertGreater(a['upperCurve'][1],.03)
        self.assertLessEqual(a['upperCurve'][1],.03*1.28)
        self.assertEqual(priors['upperCurve']['value'][1],.030)

    def test_gum_requires_two_agreeing_sides(self):
        with tempfile.TemporaryDirectory() as root:
            fit=SimpleNamespace(d=Path(root))
            im=np.full((300,440,3),[178,97,83],dtype='B')
            path=fit.d/'stretch.png'
            mask=np.zeros((180,320),'B')
            mask[60:71,137:183]=1
            macro=np.full((*mask.shape,3),[173,95,84],dtype='B')
            p=np.full((478,2),[220.,162.])
            p[468,0]-=108.
            p[473,0]+=108.
            with patch('observations.points',return_value=p):
                Image.fromarray(im).save(path)
                np.testing.assert_allclose(gum_sample(fit,macro,mask),[178,97,83],atol=1.)
                im[:,:220]=[74,45,33]
                Image.fromarray(im).save(path)
                self.assertIsNone(gum_sample(fit,macro,mask))
                self.assertIsNone(gum_sample(fit,macro,mask*0))

    def test_open_row_colour_cannot_create_unseen_samples(self):
        self.assertEqual(response({}),{})
        bands={'maxilla':dict(rgb=[200,200,200]),'tongue':dict(rgb=[81,81,81])}
        data=response(dict(bands=bands))
        self.assertNotIn('lowerOpen',data)
        self.assertAlmostEqual(data['relativeLight'],.405,places=3)

    def test_inner_corner_preserves_the_measured_aperture(self):
        p=np.zeros((478,2))
        for row,y,width in [(LAB,11.,30.),(BASE,-13.,30.),(UP[1:-1],6.,27.5),(LO[1:-1],-7.,27.5)]:
            p[row,0]=np.linspace(-width,width,len(row))
            p[row,1]=y*(1.-(p[row,0]/width)**2)
        m=dict(width=60.,aperture=13.,confidence=.9,left=-30.,right=30.)
        sparse_opening(m,p)
        self.assertEqual(m['width'],60.)
        m['confidence']=.38
        sparse_opening(m,p)
        self.assertEqual(m['width'],55.)
        top,base=np.array(m['lips'])[1:3]
        self.assertAlmostEqual(top[20]-base[20],13.)
        np.testing.assert_allclose(top[[0,-1]],base[[0,-1]])


class PriorControls(unittest.TestCase):
    def test_keep_observed_jaw_and_discard_unsupported_shifts(self):
        inputs=[({},dict(jawSamples=dict(full=dict(control=.21,excursion=v)))) for v in (.04,.02,.03)]
        row=jaw_prior(inputs,'full')
        values=dict(full=row,stretch=row,unknown=row,unreliable=dict(row,spread=.32),few=dict(row,count=1))
        poses={k:dict(jawOpen=.21) for k in values if k!='unknown'}
        result=dict(jaw_targets(values,poses))
        self.assertEqual(list(result),['__full'])
        self.assertAlmostEqual(result['__full'][1],.03,places=4)
        self.assertFalse(jaw_prior(inputs[:1],'full'))

    def test_smile_bound_preserves_center_and_asymmetry(self):
        x=np.linspace(-1,1,41)
        m=dict(lips=[x,2.*x**2+3.,x,x],aperture=8.,confidence=.83)
        row=smile_arc([({'full':dict(mouth=m)},None)]*3,'full')
        before=4.*x*x+.2*x
        upper,lower=support_arc(before,before-5.,row)
        self.assertAlmostEqual(upper[20]-lower[20],5.)
        self.assertLess(upper[-1],before[-1])
        np.testing.assert_allclose(upper-upper[::-1],before-before[::-1],atol=1e-6)

    def test_tongue_requires_exposure(self):
        m=dict(lips=np.stack([np.full(41,v) for v in (18,12,2,-4)]),
               aperture=10.,tongueFraction=.21,regions=dict(tongue=[[i,9,4] for i in range(-9,10)]))
        data=[({'A':dict(mouth=m)},None)]*3
        fit=tongue_prior(data,'A')
        self.assertAlmostEqual(fit['rows'][10,1],.7)
        m['aperture']=4.
        self.assertFalse(tongue_prior(data,'A'))


class LocalSupport(unittest.TestCase):
    def test_loose_lock_moves_only_in_unsupported_depth(self):
        from hair_profile_lock import support
        from hair_reconstruction import front
        v=np.linspace(-78.,92.,120)
        guide=np.c_[np.full_like(v,-53.),v,np.zeros_like(v)]
        target=guide.copy()
        target[:,2]=8.+29.*np.minimum(1.,np.arange(len(v))/21)
        moved,amount=support(target,guide[None],np.zeros((1,3)),60.)
        self.assertGreater(amount,16.)
        np.testing.assert_array_equal(moved[0],target[0])
        np.testing.assert_allclose(front(moved),front(target),atol=1.e-6)
        self.assertLess(moved[59,2],16.)
        nearby,_=support(guide,target[None],np.zeros((1,3)),60.)
        np.testing.assert_array_equal(nearby,guide)

    def test_frontal_evidence_rejects_occlusion_turn_and_parted_lips(self):
        # Pixel coordinates with 200 pixels between the pupils.
        p=np.zeros((478,2))
        p[468,0]=-100.
        p[473,0]=100.
        p[152,1]=344.
        p[[159,386],1]=-16.
        p[[145,374],1]=16.
        p[[33,133,362,263],0]=[-140.,-60.,60.,140.]
        p[LEFT,0]=-190.
        p[RIGHT,0]=190.
        p[LEFT,1]=p[RIGHT,1]=np.arange(8)*18.+81.
        q=p.copy()
        q[LEFT,0]-=6.
        q[RIGHT,0]+=6.
        result=compare(q+437.,p+469.,64.)
        np.testing.assert_allclose(result['width'],6.*64./200.)
        for at,offset in ((13,(0,16)),(1,(26,0)),(234,(48,0)),(145,(0,-31))):
            bad=q.copy()
            bad[at]+=offset
            self.assertIsNone(compare(bad,p,64.))

    def test_lip_meter_requires_both_sides_and_cannot_dye_surrounding_skin(self):
        from reflectance import lip_tone
        mouth=dict(width=46.,left=-23.,right=23.,lips=np.tile(np.array([7.,0.,0.,-7.])[:,None],41))
        f=SimpleNamespace(studies={'neutral':{'mouth':mouth}})
        x,y=np.meshgrid(np.linspace(-28.,28.,353),np.linspace(-11.,11.,141))
        p=np.stack([x,y,np.zeros_like(x)],2).reshape(-1,3)
        face=np.tile([0.,0.,1.],(len(p),1))
        lip=(abs(p[:,0])<22.)&(abs(p[:,1])<7.)
        labels=np.zeros_like(p)
        labels[lip,1]=255.
        expected=np.full_like(p,110.)
        source=expected+np.where(p[:,1:2]>0,8.,-6.)
        shift,valid=lip_tone(f,p,source,labels,expected,face)
        self.assertEqual(np.max(valid[~lip]),0.)
        outside=abs(p[:,1])>2.
        self.assertEqual(np.min(shift[(valid>.8)&outside]),-6.)
        self.assertEqual(np.max(shift[(valid>.8)&outside]),8.)
        labels[p[:,0]<0]=0
        self.assertIsNone(lip_tone(f,p,source,labels,expected,face))

    def test_brow_response_requires_shaft_and_local_skin_on_both_sides(self):
        x,y=np.meshgrid(np.linspace(-55.,55.,401),np.linspace(8.,34.,111))
        p=np.stack([x,y,np.zeros_like(x)],2).reshape(-1,3)
        mask=(abs(p[:,0])>16.)&(abs(p[:,0])<43.)&(p[:,1]<19.)&(p[:,1]>13.)
        labels=np.tile([255.,0.,0.],(len(p),1))
        labels[mask,1]=255.
        ns=np.tile([0.,0.,1.],(len(p),1))
        source=np.full_like(p,150.)
        source[mask]=52.
        seen=source.copy()
        seen[mask]+=27.
        def meter():
            return brow_response(p,labels,source,seen,np.ones(len(p)),ns,np.ones(x.shape,bool))
        strength,confidence=meter()
        self.assertGreater(np.mean(strength[mask]*confidence[mask]),17.)
        self.assertEqual(confidence[p[:,1]>30.].max(),0.)
        labels[p[:,0]<0,1]=0.
        self.assertIsNone(meter())

    def test_shaded_wall_is_independent_of_skin_tone_and_needs_two_reliable_rims(self):
        from alar import wall_return
        from nostril_fit import response,COORD
        x,y=COORD.transpose(2,0,1)
        tile=np.full((*x.shape,3),168,'B')
        self.assertIsNone(response(tile))
        tile[(x/3.5)**2+(y/1.94)**2<1.]=60
        a=response(tile)
        b=response(tile//2)
        self.assertAlmostEqual(a['contrast'],b['contrast'],places=2)
        self.assertTrue(.05<wall_return([a,b])<=.45)
        for other in (None,dict(b,trust=.03),dict(b,contrast=.89),dict(b,area=1.)):
            self.assertEqual(wall_return([a,other]),0.)

    def test_iris_dye_does_not_mistake_green_for_brown(self):
        from bake import iris_balance
        green=iris_balance([92.,98.,61.])
        neutral=iris_balance([90.,90.,90.])
        np.testing.assert_allclose(green,neutral)
        self.assertLess(iris_balance([92.,53.,61.])[1],green[1]-.08)
