"""Small deterministic tests without reference files, Blender or a remote client."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'pipeline')]
import capture_set
import workflow
import hair
import hair_reference as ref
from base import unit
from hair_config import settings, STYLES
from hair_field import tensor
from hair_fit import Scalp
from hair_guides import guides, children, sample, crown_turn
from hair_cards import frames
from hair_trace import trace
from hair_segments import Surface,subdivide,lift_tangents
from hair_anatomy import distances
from hair_growth import validate as validate_growth,close_gaps
from hair_fibres import random_hair,interior
from hair_skin import bind as bind_skin,follow,skin_vertices,pack


class CollisionTests(unittest.TestCase):
    def test_scalp_locks_reference_mesh_current_mesh_and_camera(self):
        from hair_growth import registered,VIEWS
        from vault_mesh import SCALP_BUDGET
        with tempfile.TemporaryDirectory() as tmp,patch('hair_growth.geometry',return_value='published'),\
                patch('hair_growth.camera',return_value=(np.zeros(3),np.ones(3),240.)):
            face=Path(tmp)/'face.glb'
            study=dict(geometry='original',widthMm=240.,offsetMm=[1.]*3,order=VIEWS)
            self.assertFalse(registered(face,study))
            self.assertTrue(registered(face,dict(study,geometry='published')))
            basis=dict(geometry='published',reference='original',referenceBudget=SCALP_BUDGET,method='vault-v4')
            def stamp(**changes):
                workflow.write(face.with_suffix('.json'),dict(scalpRegistration=dict(basis,**changes)))
            stamp()
            self.assertTrue(registered(face,study))
            self.assertTrue(registered(face,dict(study,geometry='other-lod',referenceGeometry='original')))
            for change in (dict(geometry='other'),dict(widthMm=243.),dict(order=VIEWS[::-1]),
                           dict(offsetMm=[1.,2.,1.]),dict(referenceGeometry='unrelated')):
                with self.subTest(study=change):
                    self.assertFalse(registered(face,dict(study,**change)))
            for change in (dict(geometry='old export'),dict(reference='other'),dict(method='other'),
                           dict(referenceBudget=SCALP_BUDGET-2)):
                stamp(**change)
                self.assertFalse(registered(face,study))

    def test_registration_rejects_an_unrelated_render_cage(self):
        from types import SimpleNamespace
        from hair_growth import registration
        pts=np.zeros((3,3))
        with patch('vault_mesh.refine',return_value=(pts,np.array([[0,1,2]]))),\
                patch('hair_growth.geometry',side_effect=['actual','different']):
            with self.assertRaisesRegex(ValueError,'does not reproduce'):
                registration(None,SimpleNamespace(ground=0.,scale=1.),None,None,1000)

    def test_temple_repair_preserves_hairline_larger_gaps_and_anatomical_exclusions(self):
        area=np.ones((40,60),'uint8')
        area[:,:2]=0
        area[4:7,:14]=0          # an open recession
        area[10:13,8:26]=0      # enclosed narrow gap
        area[15:18,8:26]=0      # intersects an exclusion
        area[10:30,32:46]=0     # broad area of hair loss
        allowed=np.ones_like(area,dtype=bool)
        allowed[16,15]=False
        expected=area.copy()
        expected[10:13,8:26]=1
        self.assertEqual(close_gaps(area,allowed,np.full(area.shape,.5)),1)
        np.testing.assert_array_equal(area,expected)

    def setUp(self):
        self.s=Surface([[-1,-1,0],[1,-1,0],[0,1,0]],[[0,1,2]])

    def test_shell_warning_rechecks_actual_triangle_and_edge(self):
        from types import SimpleNamespace
        with patch.object(sys,'path',[str(ROOT/'scripts'),*sys.path]):
            from hair_clearance import check_shell
        scalp=SimpleNamespace(v=np.array([[-1.,-1.,0.],[1.,-1.,0.],[0.,1.,0.]]),
                              tri=np.array([[0,1,2]]))
        flags=check_shell(scalp,np.array([[0.,0.,-.25],[0.,0.,.4],[0.,2.,1.]]))
        self.assertEqual(flags['checkedPoints'],3)
        self.assertEqual(flags['onOrBehindPlane'],1)
        self.assertEqual(flags['minSignedMm'],-.25)
        self.assertAlmostEqual(flags['maxSignedMm'],np.sqrt(2.),places=5)

    def test_expression_attachment_samples_the_near_surface_and_leaves_free_tips(self):
        from types import SimpleNamespace
        v=np.array([[-1.,-1.,0.],[1.,-1.,0.],[0.,1.,0.]])
        tri=np.array([[0,1,2]])
        s=SimpleNamespace(center=np.array([0,0,-20]),v=v,tri=tri,collider=self.s)
        p=np.array([[[0.,0.,0.],[0.,0.,1.],[0.,0.,24.]]])
        links=bind_skin(s,p,[0],np.array([[.25,.25,.5]]))
        delta=follow(tri,np.array([[0,0,1.],[0,0,0.],[0,0,2.]]),links)
        np.testing.assert_allclose(delta[0,:,2],[1.25,1.25,0],atol=.00005)
        np.testing.assert_allclose(follow(tri,v,skin_vertices(tri,[2,0])),v[[2,0]])
        with self.assertRaises(ValueError):pack(np.array([65536]),np.array([[1.,0.,0.]]))

    def test_both_endpoints_clear_but_chord_pierces(self):
        start=np.array([[0,0,1],[0,0,-1],[0,0,1],[0,0,0],[2,0,1]],float)
        end=np.array([[0,0,-3],[0,0,1],[0,0,.01],[0,0,1],[2,0,-1]],float)
        hit,t=self.s.test(start,end)
        np.testing.assert_array_equal(hit,[0,0,-1,-1,-1])
        np.testing.assert_allclose(t[:2],[.25,.5])
        with self.assertRaises(ValueError):self.s.test(start,end[:2])
        with self.assertRaises(ValueError):Surface([[0,0,0]],[[0,1,2]])

    def test_interpolated_crossing_missed_by_the_control_polygon(self):
        q=np.array([[[-.5,0,2],[-.15,0,.05],[.15,0,.05],[.5,0,2]]])
        self.assertTrue((self.s.trace(q)<0).all())
        self.assertEqual((self.s.trace(subdivide(q,4))>=0).sum(),2)
        np.testing.assert_allclose(subdivide(q,4)[:,::4],q)

    def test_cubic_dip_enters_and_leaves_between_two_quarter_samples(self):
        x=np.arange(-1.,3.)
        p=np.stack([x*.2,x*0,(x-.1)**2-.0025],axis=1)[None]
        self.assertFalse((self.s.trace(subdivide(p,4))>=0).any())
        hits,t=self.s.curves(p)
        np.testing.assert_array_equal(hits,[[-1,0,-1]])
        self.assertAlmostEqual(t[0,1],.05,places=5)
        self.assertTrue((self.s.curves(p+[5,0,0])[0]<0).all())
        self.assertTrue((self.s.curves(p+[0,0,.003])[0]<0).all())
        reverse=Surface([[-1,-1,0],[1,-1,0],[0,1,0]],[[2,1,0]])
        hit,t=reverse.curves(p[:,::-1])
        self.assertEqual(hit[0,1],0)
        self.assertAlmostEqual(t[0,1],.85,places=5)

    def test_cubic_linear_limit_and_root_exemption(self):
        p=np.array([[[0.,0.,.005],[0.,0.,-1]],[[0.,0.,.02],[0.,0.,-1]]])
        hit,t=self.s.curves(p)
        np.testing.assert_array_equal(hit,[[-1],[0]])
        self.assertAlmostEqual(t[1,0],.02/1.02,places=6)
        self.assertEqual(self.s.curves(p,root_skip=0)[0][0,0],0)
        with self.assertRaises(ValueError):self.s.curves(p[:,:1])
        with self.assertRaises(ValueError):self.s.curves(p,np.nan)

    def test_wind_on_neighbours_bends_a_stationary_span_between_samples(self):
        x=np.arange(-2.,3.)
        p=np.stack([x*.12,x*0,(x-.56)**2+.0002],axis=1)[None]
        exposure=np.array([[0.,.01,0.,0.,.01]])
        wind=np.array([0.,0.,1.])
        bent=p+exposure[...,None]*wind
        self.assertTrue((self.s.trace(subdivide(bent,4))<0).all())
        self.assertTrue((self.s.curves(p)[0]<0).all())
        self.assertEqual(self.s.curves(bent)[0][0,2],0)
        safe=self.s.curve_motion(p,exposure,wind)
        self.assertTrue(.1<safe[0,2]<.2)
        limited=exposure*safe[0,2]
        self.assertEqual(self.s.curve_motion(p,limited,wind).min(),1.)
        self.assertEqual(self.s.curve_motion(p+[5,0,0],exposure,wind).min(),1.)
        self.assertTrue((self.s.curves(p+limited[...,None]*wind)[0]<0).all())
        with self.assertRaises(ValueError):self.s.curve_motion(p,-exposure,wind)

    def test_cubic_bound_includes_opposite_phases_and_oblique_wind(self):
        rng=np.random.default_rng(413)
        p=rng.normal(size=(192,6,3))
        p[:,:,2]=np.abs(p[:,:,2])+.5
        weights=rng.uniform(0.,2.,p.shape[:2])
        weights[:,0]=0
        axis=np.array([1.,-.7,-1.3])
        from hair_fibres import widen_intervals
        from scipy.ndimage import minimum_filter1d
        safe=self.s.curve_motion(p,weights,axis)
        self.assertTrue((safe<1.).any())
        cap=minimum_filter1d(widen_intervals(safe),3,axis=1)
        for _ in range(12):
            drive=weights*cap*rng.uniform(-1.,1.,weights.shape)
            moved=p+drive[...,None]*axis
            self.assertTrue((self.s.curves(moved)[0]<0).all())
            self.assertTrue((self.s.trace(subdivide(moved,32))<0).all())

    def test_derivative_at_the_skin_precedes_the_first_subdivision(self):
        from types import SimpleNamespace
        v=np.array([[-1.,-1.,0.],[1.,-1.,0.],[0.,1.,0.]])
        s=SimpleNamespace(v=v,tri=np.array([[0,1,2]]),collider=self.s)
        p=np.array([[[0.,0.,0.],[.5,0,.001],[1.,0,.18]],
                    [[0.,0.,0.],[.5,0,.25],[1.,0,.4]]])
        original=p.copy()
        self.assertLess(subdivide(p,4)[0,1,2],0.)
        self.assertEqual(lift_tangents(s,p,[0,0]),1)
        np.testing.assert_array_equal(p[:,[0,2]],original[:,[0,2]])
        np.testing.assert_array_equal(p[1],original[1])
        self.assertGreater(subdivide(p,32)[:,1:,2].min(),0.)

    def test_sweep_catches_contact_at_an_intermediate_wind(self):
        a,b=[-.3,0,1],[.3,0,1]
        delta=np.array([0.,0.,3.])
        self.assertEqual(self.s.test(a-delta,b-delta)[0],-1)
        safe=self.s.sweep(a,b,delta,delta)
        self.assertTrue(.25<safe<1/3)
        self.assertEqual(self.s.sweep(a,b,delta*safe,delta*safe),1)
        self.assertEqual(self.s.sweep(a,b,delta*0.,delta*0.),1)

    def test_triangle_fully_crosses_card_interior(self):
        p=np.array([[[[0,-2,-2],[0,2,-2]],[[0,-2,2],[0,2,2]]]],float)
        self.assertTrue((self.s.trace(p[:,:,0])<0).all())
        self.assertTrue((self.s.trace(p[:,:,1])<0).all())
        self.assertTrue(interior(self.s,p)[0,0])
        self.assertFalse(interior(self.s,p+[3,0,0])[0,0])

    def test_distance_walk_crosses_uv_seam_and_follows_folds(self):
        v=np.array([[0.,0,0],[10,0,0],[10,1,0],[10,0,0],[10,1,0],[0,.1,0]])
        d=distances(v,np.array([[0,1,2],[3,4,5]]),[0])
        self.assertEqual(d[1],d[3])
        self.assertGreater(d[5],19.)

    def test_graphics_seeds_repeat(self):
        a=random_hair(np.arange(128))
        np.testing.assert_array_equal(a,random_hair(np.arange(128)))
        self.assertTrue(np.all((a>=0)&(a<1)))
        self.assertGreater(float(a.std()),.22)


class Sphere:
    """A smooth head with a known metric surface, independent of the actor rigs."""
    axes = np.array([75.,99.,94.])
    ipd = 65.
    center = np.array([0.,10.,-63.])
    volume = None
    normal = Scalp.normal
    clear = Scalp.clear
    limit = Scalp.limit
    boundary = Scalp.boundary
    def __init__(self,style='swept',**fields):
        self.cfg = settings(dict(guides=520,style=style,**fields))
        self.photo = dict(method='anatomical prior',hairlineMm=[72.]*35)
        self.bound = self.boundary(np.linspace(-np.pi,np.pi,721))
    def surface(self,q):
        return self.center+self.axes*q
    def bind(self,q):
        return self.surface(q),np.zeros(len(q),'i'),np.tile([1.,0.,0.],(len(q),1))


class GuideTests(unittest.TestCase):
    def test_inferred_depth_is_confined_to_unobserved_axis_and_free_end(self):
        from types import SimpleNamespace
        from hair_projection import complete
        t=np.linspace(0,1,65)
        p=np.zeros((34,len(t),3))
        p[:,:,1]=52-116*t
        p[:,:,0]=2*np.sin(t*np.pi)
        p[:32,:,2]=5*np.sin(t*7)+np.linspace(-.8,.8,32)[:,None]
        free=np.arange(len(p))>=32
        trim=np.ones(len(p))
        scalp=SimpleNamespace(ipd=62.,clear=lambda q,pad:q)
        def verify(axis,view):
            records=[[32,[[view,7]],.25,1],[33,[[view,8],[view+1,2]],.25,1]]
            original=p.copy()
            if axis==0:original=original[:,:,::-1].copy()
            results=[]
            fine=np.zeros_like(free)
            for i in range(2):
                paths=original.copy()
                stats={'separateStrokes':{'guides':records}}
                complete(scalp,paths,free,fine,stats,trim)
                self.assertEqual(stats['singleViewDepth']['guides'],1)
                self.assertGreater(np.ptp(paths[32,:,axis]),2.)
                changed=paths!=original
                changed[32,17:,axis]=False
                self.assertFalse(changed.any())
                results.append(paths)
            np.testing.assert_array_equal(*results)
            blocked=SimpleNamespace(ipd=62.,clear=lambda q,pad:q+1.)
            for guard,offset in ((blocked,0.),(scalp,100.)):
                paths=original.copy()
                paths[32,:,axis]+=offset
                prior=paths.copy()
                complete(guard,paths,free,fine,stats,trim)
                np.testing.assert_array_equal(paths,prior)
        verify(2,0)
        verify(0,1)

    def test_missing_depth_abstains_for_degenerate_or_unsupported_tracks(self):
        from hair_projection import Support,extrapolate,ANCHOR_DECAY_MM
        zero=np.zeros((8,3))
        self.assertIsNone(Support(np.stack([zero]*4),63.).turn(zero,0))
        self.assertIsNone(Support(np.stack([zero]*2),63.).turn(zero,2))
        with self.assertRaises(ValueError):Support(np.stack([zero]*4),63.).turn(zero,1)
        self.assertEqual(extrapolate(0.,-.5),0.)
        self.assertLessEqual(abs(extrapolate(180.,-.5)),.5*ANCHOR_DECAY_MM)

    def test_crown_turn_keeps_bindings_and_leaves_the_front_and_ears_alone(self):
        s=Sphere('curls')
        theta=np.linspace(-.65,.88,520)
        q=np.stack((np.zeros_like(theta),np.cos(theta),np.sin(theta)),1)
        roots=s.surface(q)
        t=np.linspace(0,1,81)[None,:]
        original=np.broadcast_to(roots[:,None],(len(roots),t.size,3)).copy()
        available=np.arange(len(roots))%4!=0
        p=original.copy()
        crown_turn(s,roots,p,t,available)
        np.testing.assert_allclose(p[:,0],roots,atol=1.e-10)
        excluded=(theta>.30)|~available
        np.testing.assert_array_equal(p[excluded],original[excluded])
        self.assertGreater((p[:,-1,2]<roots[:,2]-15.).sum(),80)
        repeat=original.copy()
        crown_turn(s,roots,repeat,t,available)
        np.testing.assert_array_equal(p,repeat)

    def test_illegal_recipes(self):
        for invalid in [None,dict(style='wig'),dict(volume=1),dict(growth=1),dict(maps=True),dict(seed=-1),
                        dict(guides=501.),dict(children=True),dict(color='alice'),dict(curl=np.nan),
                        dict(flyaways=.53),dict(roughness=float('inf')),dict(extra=1)]:
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):
                settings(invalid)

    def test_arc_cut(self):
        p = np.array([[[0.,0.,0.],[0,2,0],[6,2,0]],[[1,0,0],[1,1,0],[1,11,0]]])
        result = sample(p,np.array([[0,.5,1.],[0,.25,.5]]))
        np.testing.assert_allclose(result[0],[[0,0,0],[2,2,0],[6,2,0]])
        np.testing.assert_allclose(result[1],[[1,0,0],[1,2.75,0],[1,5.5,0]])

    def test_all_presets_bind_deterministically_and_cut(self):
        for style in STYLES:
            with self.subTest(style=style):
                s = Sphere(style,tuck=.6)
                a = guides(s)
                b = guides(s)
                self.assertEqual(len(a.points),s.cfg['guides'])
                for k,v in vars(a).items():
                    np.testing.assert_array_equal(v,getattr(b,k))
                    self.assertTrue(np.isfinite(v).all())
                distance = np.linalg.norm((a.points-s.center)/s.axes,axis=-1)
                np.testing.assert_allclose(distance[:,0],1,atol=1e-6)
                self.assertGreaterEqual(distance.min(),.9999)
                cut = guides(Sphere(style,cut=.62,tuck=.6))
                np.testing.assert_array_equal(a.points[:,0],cut.points[:,0])
                def length(p):
                    return np.linalg.norm(np.diff(p,axis=1),axis=2).sum()
                self.assertAlmostEqual(length(cut.points)/length(a.points),.62,delta=.052)
                self.assertFalse(np.array_equal(a.points[:,0],guides(Sphere(style,seed=12)).points[:,0]))

    def test_children_taper_and_transport(self):
        s = Sphere('curls')
        g = guides(s)
        ids = np.repeat(np.arange(12),4)
        p,radius,_,bary = children(s,g,ids,np.random.default_rng(42))
        np.testing.assert_allclose(np.linalg.norm((p[:,0]-s.center)/s.axes,axis=-1),1)
        np.testing.assert_allclose(bary.sum(1),1)
        self.assertTrue((radius[:,-1]<radius[:,0]).all())
        flow,width,normal = frames(s,p,np.zeros((len(p),1,1)))
        for v in (flow,width,normal):
            np.testing.assert_allclose(np.linalg.norm(v,axis=-1),1,atol=1e-6)
        np.testing.assert_allclose((width*flow).sum(-1),0,atol=1e-6)

    def test_dense_orientation(self):
        blank = np.zeros((96,96,3),'f')
        ridges = blank.copy()
        ridges[:,::5,:] = 241
        field = tensor(ridges,blank,np.ones(blank.shape[:2],bool))
        self.assertLess(float(field[20:76,20:76,0].mean()),-.97)
        np.testing.assert_allclose(field[...,1],0,atol=.00001)
        np.testing.assert_array_equal(tensor(blank,blank,np.ones(blank.shape[:2],bool)),0)

    def test_two_visible_scan_locks(self):
        phase = np.arange(24)*np.pi/12
        xyz,faces = [],[]
        for x in (-7.,8.):
            start = len(xyz)
            for y in range(0,43,3):
                xyz.extend(np.c_[x+2.6*np.cos(phase)+.04*y,np.full_like(phase,y),2.6*np.sin(phase)])
            for j in range(14):
                for i in range(24):
                    a,b = start+24*j+i,start+24*j+(i+1)%24
                    faces.extend([[a,b,b+24],[a,b+24,a+24]])
        tracks = trace(np.array(xyz),np.array(faces))
        self.assertEqual(len(tracks),2)
        self.assertTrue(all(np.ptp(t[:,1])>38 for t in tracks))


class Contract(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.d = Path(temp.name)

    def test_only_named_unchanged_studies_can_enter_viewer(self):
        from hair_plates import verify
        dest=self.d/'study'
        dest.mkdir()
        f=dest/'hair-left.jpg'
        f.write_bytes(b'plate')
        sha=capture_set.digest(f)
        self.assertEqual(verify(self.d,{'hair-left':sha}),[f])
        for invalid in [None,['hair-left'],{'../hidden':sha},{'private':sha},
                        {'hair-views':sha},{'hair-left':'wrong'}]:
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):
                verify(self.d,invalid)
        (dest/'hair-right.jpg').symlink_to(f)
        with self.assertRaises(ValueError):verify(self.d,{'hair-right':sha})

    def test_motion_audit_rejects_missing_layers_loads_or_duplicate_levels(self):
        with patch.object(sys,'path',[str(ROOT/'scripts'),*sys.path]):
            from hair_audit import index, validate_motion, verify_peaks
        cases=dict(centers=0,edges=0,earEdges=0,interiors=0,fibres=0)
        frames=[dict(clip='Turn@'+str(i),keys=2,driftMm=.0002,contacts={'gust':cases})
                for i in (0,3)]
        row=dict(subject='one',lod=0,samples=2,poses=frames,posesWithHits=0,keyframesScored=4,maxDriftMm=.0002)
        fields=['subject','lod']
        self.assertEqual(index([row],[('one',0)],fields,'pins')[('one',0)],row)
        with self.assertRaises(ValueError):index([row,row],[('one',0)],fields,'pins')
        with self.assertRaises(ValueError):index([row],[('one',0),('one',1)],fields,'pins')
        validate_motion(row,['gust'],'test')
        verify_peaks(row,[('Turn',4)],2,'test')
        with self.assertRaises(ValueError):verify_peaks(row,[('Turn',6)],2,'test')
        with self.assertRaises(ValueError):validate_motion(row,['gust','0'],'test')
        cases['fibres']=1
        with self.assertRaises(ValueError):validate_motion(row,['gust'],'test')
        del cases['fibres']
        with self.assertRaises(ValueError):validate_motion(row,['gust'],'test')
        row['lod']=1
        validate_motion(row,['gust'],'test')
        frames[1]['clip']='Turn@1'
        with self.assertRaises(ValueError):verify_peaks(row,[('Turn',4)],2,'test')

    def test_extra_paid_stages_are_explicit(self):
        plan = lambda **kw: workflow.schedule(self.d,face_only=True,fitted=True,**kw)
        default = plan()
        simple = plan(hair='crop')
        self.assertEqual(default['imageOutputs'],simple['imageOutputs'])
        self.assertEqual(default['studioStages'],simple['studioStages'])
        self.assertEqual(simple['stages'][-4]['stage'],'hair')
        full = plan(hair='knot',hair_mask=True,hair_study=True)
        self.assertEqual(full['imageOutputs'],default['imageOutputs']+10)
        self.assertEqual(full['studioStages'],[*default['studioStages'],'hair'])
        (self.d/'hair').mkdir()
        for f in ref.required(self.d,True):f.touch()
        cached = plan(hair='recipe',hair_study=True)
        self.assertEqual(cached['imageOutputs'],default['imageOutputs'])
        self.assertEqual(cached['studioStages'],default['studioStages'])

    def test_scan_does_not_transfer_to_different_style(self):
        workflow.write(self.d/'hair.json',dict(style='swept',maps=True,volume=True))
        self.assertTrue(hair.config(self.d,'recipe')['maps'])
        self.assertFalse(hair.config(self.d,'crop')['volume'])
        with self.assertRaises(ValueError):
            workflow.hair_recipe(self.d,'curls',True)

    def test_growth_applies_to_every_style_but_rejects_mismatched_images(self):
        d=self.d
        h=d/'hair'
        h.mkdir()
        (d/'concept.png').write_bytes(b'portrait')
        for part,refs in [('base',[]),('buzz',[h/'scalp-base.png',d/'concept.png']),('mask',[h/'scalp-buzz.png'])]:
            png=h/f'scalp-{part}.png'
            png.write_bytes(part.encode())
            workflow.write(png.with_suffix('.json'),dict(sha256=capture_set.digest(png),
                           inputs={f.name:capture_set.digest(f) for f in refs}))
        self.assertEqual(len(validate_growth(d)),6)
        for style in STYLES:self.assertTrue(hair.config(d,style)['growth'])
        (d/'concept.png').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'Scalp study'):validate_growth(d)

    def test_studio_receipt_excludes_private_transfer(self):
        f = self.d/'volume.json'
        f.with_suffix('.glb').write_bytes(b'demo')
        workflow.write(f,dict(provider='Studio',hashes={'front':'data'},task={'id':'private'},export={'url':'private'}))
        public = capture_set.public_receipt(f)
        self.assertNotIn(b'private',public)
        self.assertEqual(json.loads(public)['hashes'],{'front':'data'})
        before = capture_set.input_digest(f)
        f.write_bytes(public)
        self.assertEqual(before,capture_set.input_digest(f))

    def test_tiles_cached_and_mismatch_detected(self):
        path = self.d/'views.png'
        image = np.full((1024,1024,3),255,'uint8')
        for i in range(4):
            cv2.circle(image,(256+i%2*512,256+i//2*512),150,(20,20,20),-1)
        cv2.imwrite(str(path),image)
        ref.split(path)
        with patch.object(cv2,'imwrite',side_effect=AssertionError):
            ref.split(path)
        Image.new('RGB',(512,512)).save(self.d/'east.jpg')
        with self.assertRaisesRegex(ValueError,'Stale'):
            ref.split(path)

    def test_manual_changes_survive_publication(self):
        scene = self.d/'hair.blend'
        scene.write_bytes(b'original')
        workflow.write(self.d/'hair.json',dict(files={'hair.blend':capture_set.digest(scene)}))
        hair.protect_edit(self.d)
        scene.write_bytes(b'modified')
        with self.assertRaisesRegex(ValueError,'from-blend'):hair.protect_edit(self.d)
        scene.write_bytes(b'original')
        (self.d/'other.blend').write_bytes(b'copy')
        with self.assertRaisesRegex(ValueError,'extra'):hair.protect_edit(self.d)

    def test_failed_catalog_rolls_back_both_directories(self):
        stage = self.d/'staging'
        for key in ('local','web'):
            (stage/key).mkdir(parents=True)
            (stage/key/'candidate').touch()
            (self.d/key).mkdir()
            workflow.write(self.d/key/'hair.json',dict(files={}))
        def rejected():raise RuntimeError('catalog')
        with self.assertRaisesRegex(RuntimeError,'catalog'):
            hair.install(stage,self.d/'local',self.d/'web',rejected)
        for key in ('local','web'):
            self.assertTrue((self.d/key/'hair.json').exists())
            self.assertTrue((stage/key/'candidate').exists())


if __name__=='__main__':unittest.main()
