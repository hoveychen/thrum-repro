"""Local invariants for the photographic and compact builds."""
import json
from pathlib import Path
import sys,tempfile,unittest
from types import SimpleNamespace
from threading import Event
from unittest.mock import patch
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
import banana
from capture_set import digest
from compact_fit import TEMPLATE,targets,REAL,regularize_skull
from portrait_capture import is_photo, use_pigment, local_atlas
from portrait_pigment import combine,transfer
from hair_reconstruction import portrait,outline
from skin_relief import use_luminance
from virtual_camera import registration
from hair_palette import diffuse_colour
from hair_tails import eye_clearance,profile_depth
from hair_profile_lock import projected
sys.path.insert(0,str(ROOT/'scripts'))
from audit import expression_contract


class GroomConstraints(unittest.TestCase):
    def test_diffuse_bound(self):
        for rgb in ([75,75,75],[245,200,160],[125,121,119]):
            np.testing.assert_array_equal(diffuse_colour(rgb,1),rgb)
        red=[84,37,18]
        np.testing.assert_array_equal(diffuse_colour(red,0),red)
        tint=diffuse_colour(red,1)
        self.assertGreater(tint[0],red[0])
        self.assertLess(tint[2],red[2])
        self.assertGreaterEqual(tint.min(),.36*min(red))

    @staticmethod
    def side():
        return SimpleNamespace(color=None,scale=np.array([1.,1.]),
                         xy=lambda p:(np.stack([120.+p[...,2],120.-p[...,1]],-1),None))

    def test_single_side_only_moves_z_and_keeps_root(self):
        p=np.c_[np.full(45,64.),np.linspace(40,-40,45),np.linspace(0,30,45)]
        masks=[np.maximum(0.,np.indices((241,241))[1]-122.)]*4
        views=[self.side()]*4
        adjusted=profile_depth(p,60.,views,masks)
        self.assertIsNotNone(adjusted)
        np.testing.assert_array_equal(p[0],adjusted[0])
        np.testing.assert_array_equal(p[:,:2],adjusted[:,:2])
        self.assertLess(abs(adjusted[-1,-1]),abs(p[-1,-1]))
        self.assertIsNone(profile_depth(p,60.,views,[np.ones((241,241))*30]*4))
        p[:,0]=30
        self.assertIs(profile_depth(p,60.,views,masks),p)

    @patch('portrait_capture.photographic',return_value=True)
    @patch('hair_reconstruction.portrait')
    def test_clear_eyes_require_two_blank_views(self,photo,_):
        s=SimpleNamespace(ipd=60.,source=None)
        m=np.zeros((241,241),bool)
        m[:40]=True
        photo.return_value=(None,m,[120.,120.],1.,'cropped mask')
        f=eye_clearance(s)
        p=np.array([[30.,0.,12.],[30.,1.,12.],[30.,2.,12.]])
        gap=np.ones(m.shape)*20.
        self.assertTrue(f(p,self.side(),gap))
        self.assertFalse(f(p,self.side(),gap*0.))
        self.assertFalse(f(p*[1,1,-1],self.side(),gap))
        m[110:130,144:160]=True
        self.assertFalse(eye_clearance(s)(p,self.side(),gap))

    @patch('hair_profile_lock.matte')
    def test_hanging_stroke_needs_one_sided_frontal_support(self,matte):
        rows,cols=np.indices((241,241))
        matte.return_value=(((cols>=126)&(cols<137)&(abs(rows-120)<54)).astype('f'),)
        s=SimpleNamespace(ipd=60.,v=np.c_[np.zeros(125),np.arange(-62.,63.),np.full(125,8.)])
        asym=(cols<79)|(cols>181)
        self.assertIsNone(projected(s,self.side(),1,abs(cols-120)>43,[120,120],1.))
        self.assertIsNone(projected(s,self.side(),-1,asym,[120,120],1.))
        curve,width,shift=projected(s,self.side(),1,asym,[120,120],1.)
        self.assertTrue(np.all(curve[:,0]<0))
        self.assertGreater(len(curve),44)
        self.assertLess(abs(shift),10)
        self.assertGreater(width.mean(),4.)


class ExportEvidence(unittest.TestCase):
    def test_compact_cannot_claim_extra_photos_or_hide_a_missing_target(self):
        estimated=sorted(json.loads(TEMPLATE.read_text())['motion'])
        prior=dict(priorSha256=digest(TEMPLATE),observed=sorted(REAL),inferred=estimated)
        header=dict(motionPrior=prior)
        level=dict(correctives=['__'+p for p in estimated])
        fit=dict(metrics=sorted(REAL),captures=sorted(REAL),
                 scans=['front','face','west','east','back','obliqueLeft','obliqueRight'])
        self.assertEqual(expression_contract(header,fit,header,[level]),prior)
        with self.assertRaisesRegex(ValueError,'expression evidence'):
            expression_contract(header,dict(fit,captures=[*REAL,'full']),header,[level])
        with self.assertRaisesRegex(ValueError,'full-capture'):
            expression_contract(dict(header,lipAtlas={}),fit,header,[level])
        with self.assertRaisesRegex(ValueError,'transferred'):
            expression_contract(header,fit,header,[dict(correctives=level['correctives'][1:])])
        with self.assertRaisesRegex(ValueError,'calibrated'):
            expression_contract({},fit,{},[level])


class LocalOnly(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d=Path(tmp.name)
        self.dark=np.full((170,180,3),80,'uint8')
        self.image=np.full_like(self.dark,140)

    def test_profile_only_changes_new_opt_in(self):
        self.assertEqual([is_photo({}),use_pigment({}),local_atlas({}),use_luminance({})],[False,False,False,True])
        q={'captureProfile':'photographic'}
        self.assertEqual([is_photo(q),use_pigment(q),local_atlas(q),use_luminance(q)],[True,True,True,False])
        for fn,cfg in ((use_pigment,{'portraitPigment':'yes'}),(is_photo,{'captureProfile':'X'}),
                        (local_atlas,{'uvSource':'X'}),(use_luminance,{'skinRelief':'X'})):
            with self.assertRaises(ValueError):fn(cfg)

    def test_even_light_and_unsupported_pixels_stay_put(self):
        trust=np.ones(self.dark.shape[:2],'f')
        pixels,weight=combine(self.image,self.dark,trust,125.)
        self.assertLess(float(abs(pixels-140.).max()),.01)
        rng=np.random.default_rng(42)
        textured=(self.image+rng.integers(-12,13,self.image.shape)).astype('uint8')
        trust[:,:90]=0
        pixels,weight=combine(self.image,textured,trust,125.)
        np.testing.assert_array_equal(self.image[:,:90],pixels[:,:90])
        self.assertGreater(float(np.std(pixels[:,120:])),1.)
        self.assertTrue(np.all((weight>=0.)&(weight<=.89)))
        pixels,_=combine(self.image,np.zeros_like(self.dark),trust,125.)
        np.testing.assert_array_equal(self.image,pixels)

    def test_missing_and_stale_mask(self):
        d=self.d
        self.assertEqual(transfer(d,self.image)[2]['state'],'no concept mask')
        pts=np.zeros((478,2))
        pts[234],pts[454],pts[468],pts[473]=[0,90],[179,90],[24,80],[156,80]
        for k in ('front','concept'):
            Image.fromarray(self.image).save(d/(k+'.png'))
            rec=dict(sha256=digest(d/(k+'.png')),points=pts.tolist())
            (d/(k+'.points.json')).write_text(json.dumps(rec))
        Image.fromarray(self.dark).save(d/'hairmask.png')
        (d/'hairmask.json').write_text(json.dumps(dict(inputs={'concept.png':'stale'})))
        with self.assertRaisesRegex(ValueError,'another concept'):transfer(d,self.image)

    def test_cropped_mask_only_for_observed_regions(self):
        d=self.d
        pts=np.zeros((478,2))
        pts[468]=[65,90];pts[473]=[115,90]
        (d/'concept.points.json').write_text(json.dumps(dict(points=pts.tolist())))
        Image.fromarray(self.image).save(d/'concept.png')
        labels=np.zeros_like(self.image)
        labels[:41,25:150]=[255,0,255]
        Image.fromarray(labels).save(d/'hairmask.png')
        _,mask,origin,scale,method=portrait(SimpleNamespace(ipd=62.5),d)
        self.assertEqual(method,'cropped mask')
        angles,outer,inner=outline(mask,origin,scale,62.5)
        self.assertLess(outer[len(angles)//2],origin[1]/scale)
        labels[:41,:40]=[255,0,255]
        Image.fromarray(labels).save(d/'hairmask.png')
        self.assertIsNone(portrait(SimpleNamespace(ipd=62.5),d)[1])

    def test_prior_is_relative_and_never_a_camera(self):
        base=dict(landmarks=np.ones((478,2)),mouth=dict(width=52.,left=-26.,right=26.,
                   lips=np.repeat([[7.,0.,0.,-9.]],41,axis=0).T.tolist()))
        fit=SimpleNamespace(identity=dict(captureMode='compact',priorSha256=digest(TEMPLATE)),
                            studies={k:base for k in REAL})
        inferred=targets(fit)
        self.assertEqual(len(inferred.studies),19)
        self.assertEqual(list(fit.studies),list(REAL))
        self.assertIs(inferred.studies['stretch'],base)
        for k,pose in inferred.studies.items():
            if k in REAL:continue
            self.assertTrue(pose['prior'])
            self.assertNotIn('source',pose)
            self.assertIsNone(registration(inferred,k))
            self.assertTrue(np.all(np.diff(pose['mouth']['lips'],axis=0)<=1e-8))
        fit.identity['priorSha256']='stale'
        with self.assertRaisesRegex(ValueError,'template changed'):targets(fit)

    def test_sparse_shell_keeps_face_and_full_support_exact(self):
        from capture_set import CAMERAS
        from multifit import HELD
        base=np.array([[0.,0.,.07],[0.,-.50,.1],[0.,.93,-.33],[.4,.46,-.53]])
        full=base+.02
        fit=SimpleNamespace(cfg={},eye_y=0.,eye_z=0.,v=full.copy())
        rec=regularize_skull(fit,base,set(CAMERAS)-set(HELD))
        self.assertEqual(rec['peakMm'],0.)
        np.testing.assert_array_equal(fit.v,full)
        rec=regularize_skull(fit,base,{'front','face','west','back','east',*HELD})
        self.assertEqual(rec['missingFraction'],.6)
        np.testing.assert_array_equal(fit.v[:2],full[:2])
        self.assertTrue(np.all(fit.v[2:]>base[2:]))
        self.assertTrue(np.all(fit.v[2:]<full[2:]))

    def test_sparse_shell_cannot_undo_a_fitted_ear(self):
        from pinna_outline import RIM_MM
        # Identical locations stand in for opposite sides of a deep
        # crease. Distance along the mesh distinguishes ear from scalp.
        base=np.tile([.76,.18,-.91],(6,1))
        solved=base+[0.,-.12,.04]
        fit=SimpleNamespace(cfg={},eye_y=0.,eye_z=0.,v=solved.copy())
        extent=(np.arange(5),None,np.array([0.,.5*RIM_MM,RIM_MM,RIM_MM+10.,45.]))
        regularize_skull(fit,base,{'front','west','east'},extent)
        np.testing.assert_array_equal(fit.v[:3],solved[:3])
        self.assertLess(fit.v[2,1],fit.v[3,1])
        self.assertLess(fit.v[3,1],fit.v[4,1])
        np.testing.assert_array_equal(fit.v[4],fit.v[5])

    def test_drape_boundaries_and_reserved_guides(self):
        from hair_drape_edge import follow
        (self.d/'recipe.json').write_text('{"captureProfile":"photographic"}')
        s=SimpleNamespace(ipd=60.,source=self.d)
        mask=np.zeros((400,420),'B')
        mask[:,268:374]=1
        p=np.zeros((400,65,3))
        p[:,:,0]=np.linspace(.82,1.3,len(p))[:,None]*s.ipd
        p[:,:,1]=np.linspace(1.02,-1.9,65)*s.ipd
        start=p.copy()
        locked=np.arange(len(p))%10==0
        stats={}
        with patch('hair_drape_edge.portrait',return_value=(None,mask.astype(bool),[210,180],100/60,'cropped mask')):
            follow(s,p,locked,stats)
        self.assertIn('flanks',stats)
        self.assertGreater(float(abs(p-start).max()),.1)
        np.testing.assert_array_equal(p[:,0],start[:,0])
        np.testing.assert_array_equal(p[:,-1],start[:,-1])
        np.testing.assert_array_equal(p[locked],start[locked])


class ProviderStop(unittest.TestCase):
    def test_project_limit_cancels_the_queue(self):
        limited=SimpleNamespace(status_code=429,text='Prevent exceeding monthly spending cap',headers={})
        with patch.object(banana,'_spending_pause',Event()),patch.object(banana.requests,'post',return_value=limited) as call:
            for i in range(2):
                with self.assertRaises(banana.SpendLimit):banana.post_image(Path(str(i)),'fake')
            call.assert_called_once()

    def test_short_retry_after_and_long_pause(self):
        slow=SimpleNamespace(status_code=429,text='Temporary rate limit',headers={'Retry-After':'18'})
        ok=SimpleNamespace(status_code=200)
        with patch.object(banana,'_spending_pause',Event()) as flag,patch.object(flag,'wait') as wait:
            with patch.object(banana.requests,'post',side_effect=[slow,ok]):
                self.assertIs(banana.post_image(Path('test'),'fake'),ok)
            wait.assert_called_once_with(18)
            slow.headers['Retry-After']='600'
            with patch.object(banana.requests,'post',return_value=slow) as call:
                self.assertIs(banana.post_image(Path('test'),'fake'),slow)
                call.assert_called_once()
