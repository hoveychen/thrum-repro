"""Small offline regression fixtures. No identities, renderer or paid services."""
import io,json,sys,tempfile,unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'pipeline'),str(ROOT/'scripts')]
import capture_set as cs
import cameras,review,retry,thrum
from conform import Fit
from dentition import incisal_support
from enamel import alternate
from ocular_response import source
from oral_labels import separate_enamel,separate_rows,profile_enamel,oblique_enamel


class Folder(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.d=self.root/'sources'/'delta'
        self.d.mkdir(parents=True)
    def write(self,name,data=b'sample'):
        p=self.d/name
        p.parent.mkdir(parents=True,exist_ok=True)
        if isinstance(data,dict):p.write_text(json.dumps(data))
        else:p.write_bytes(data)
        return p


class Inputs(Folder):
    def test_selective_export(self):
        self.assertEqual(cs.roster(['z1','four_b','next-7']),('z1','four_b','next-7'))
        for bad in (['.'],[],['../another'],['a','a'],['a','b/other'],'all',['a',2]):
            with self.assertRaises(ValueError):cs.roster(bad)
        self.write('subjects.json',{'subjects':['demo4']})
        self.assertEqual(cs.bundled_roster(self.d),('demo4',))

    def test_local_contact_sheets_follow_current_roster(self):
        from plate import selection
        self.write('web/public/characters/catalog.json',json.dumps([{'id':k} for k in ['a','b','c','d']]).encode())
        self.assertEqual(selection(root=self.d),('a','b','c','d'))
        self.write('subjects.json',{'subjects':['b','c']})
        self.assertEqual(selection(root=self.d),('b','c'))
        self.assertEqual(selection(['c','a'],root=self.d),('c','a'))
        with self.assertRaises(ValueError):selection(['../x'],root=self.d)

    def test_private_actor_does_not_enter_selected_viewer(self):
        import package
        for f in ('LICENSE','templates/LICENSE.ASSETS.md','docs/provenance.md','web/public/THIRD_PARTY.txt',
                  'web/dist/index.html','web/dist/assets/app.js'):
            self.write(f)
        actors=['fourth','another','private']
        self.write('web/dist/characters/catalog.json',json.dumps([{'id':k,'name':k} for k in actors]).encode())
        for k in actors:
            self.write(f'web/dist/characters/{k}/lod0.glb')
            self.write(f'web/dist/characters/{k}/asset.json',{})
        with patch.object(package,'ROOT',self.d):
            data=package.select('viewer',['another','fourth'])
            self.assertNotIn('characters/private/lod0.glb',data)
            self.assertEqual(json.loads(data['subjects.json'])['subjects'],['another','fourth'])
            self.assertEqual([x['id'] for x in json.loads(data['characters/catalog.json'])],['another','fourth'])
            with self.assertRaises(ValueError):package.select('viewer',['missing'])

    def test_missing_foundation_normal_never_queued_as_extra(self):
        missing='scan/west-normal.png'
        for name in (*cs.fitted_outputs(),*cs.FIT_INPUTS):
            if name!=missing:self.write(name)
        self.assertEqual(cs.missing_outputs(self.d),[])
        log=io.StringIO()
        with patch.object(thrum,'SOURCES',self.d.parent),patch.object(thrum,'pipeline') as call,redirect_stdout(log):
            thrum.fit_capture('delta',plan=True)
            self.assertIn(missing,log.getvalue())
            with self.assertRaisesRegex(ValueError,'west-normal'):thrum.fit_capture('delta')
            call.assert_not_called()
        self.assertEqual(len(set(cs.fitted_outputs())),len(cs.fitted_outputs()))
        self.assertFalse(set(cs.FIT_INPUTS)&set(cs.fitted_outputs()))

    def test_speech_sheet_splits_without_purchase(self):
        sheet='performance/speech0.png'
        self.assertIn(sheet,cs.missing_outputs(self.d))
        for key in cs.SPEECH[:3]:self.write(f'performance/{key}.png')
        self.assertNotIn(sheet,cs.missing_outputs(self.d))
        with self.assertRaisesRegex(ValueError,'speech0'):retry.plan(self.d,'performance/A.png')

    def test_receipt_dependencies_and_mutation(self):
        a=self.write('front.png')
        b=self.write('performance/full.png',b'expression')
        r={'inputs':{'front.png':cs.digest(a)},'sha256':cs.digest(b)}
        self.write('performance/full.json',r)
        cs.validate(self.d,fitted=False)
        a.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'changed input'):cs.validate(self.d,fitted=False)
        self.write('performance/full.json',dict(r,inputs={'../other':cs.digest(a)}))
        with self.assertRaisesRegex(ValueError,'filename'):cs.validate(self.d,fitted=False)
        b.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'Changed capture'):cs.validate(self.d,fitted=False)

    def test_guide_and_landmarks(self):
        p=self.write('scan/target-west.jpg')
        self.write('scan/cameras.json',{'views':{'west':{'sha256':cs.digest(p)}}})
        cs.validate(self.d,fitted=False)
        p.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'Guide changed'):cs.validate(self.d,fitted=False)
        p.write_bytes(b'sample')
        q=self.write('performance/full.png')
        self.write('performance/full.points.json',{'points':[],'sha256':cs.digest(q)})
        with self.assertRaisesRegex(ValueError,'measure'):cs.validate(self.d,fitted=False)

    def test_replay_receipt_privacy_and_stability(self):
        mesh=self.write('target.glb',b'glTF')
        p=self.write('target.json',{'images':['front.png'],'provider':'Studio','job_id':'private','url':'private'})
        before=cs.input_digest(p)
        safe=cs.public_receipt(p)
        self.assertNotIn(b'private',safe)
        p.write_bytes(safe)
        self.assertEqual(before,cs.input_digest(p))
        mesh.write_bytes(b'new')
        self.assertNotEqual(before,cs.input_digest(p))

    def test_fitting_overlays_depend_on_replay_inputs(self):
        from fitdata import evidence_digest
        face=SimpleNamespace(d=self.d)
        glb=self.write('lod0.glb',b'exports')
        self.write('identity.json',{})
        self.write('neutral-fit.json',{})
        self.write('target.glb',b'sculpt')
        intake=self.write('target.json',dict(provider='test',job='private'))
        self.write('front.png',b'capture')
        baseline=evidence_digest(face,glb)
        intake.write_bytes(cs.public_receipt(intake))
        self.write('scan/study-unrelated.png',b'local diagnostic')
        self.assertEqual(evidence_digest(face,glb),baseline)
        self.write('front.png',b'recapture')
        self.assertNotEqual(evidence_digest(face,glb),baseline)
        self.write('front.png',b'capture')
        self.write('identity.json',{'mouth':1})
        self.assertNotEqual(evidence_digest(face,glb),baseline)

    def test_isolated_retry(self):
        for name in cs.fitted_outputs():self.write(name)
        self.write('recipe.json',{})
        self.write('identity.json',{'old':True})
        self.write('overrides.json',{'eyes.test':1})
        self.write('.env',b'private')
        self.write('maps/skin.jpg')
        before={p.relative_to(self.d):cs.digest(p) for p in self.d.rglob('*') if p.is_file()}
        key='performance/full.png'
        plan=retry.plan(self.d,key)
        self.assertIn('performance/full-oblique.png',plan['paidOutputs'])
        self.assertIn('performance/lips-0-mask.png',plan['paidOutputs'])
        self.assertNotIn('scan/left30.png',plan['paidOutputs'])
        retry.stage(self.d,key,'new-pose')
        candidate=self.d.parent/'new-pose'
        self.assertEqual(set(plan['paidOutputs']),set(cs.missing_outputs(candidate)))
        self.assertTrue((candidate/'recipe.json').exists())
        for f in (key,'identity.json','overrides.json','.env','maps/skin.jpg'):
            self.assertFalse((candidate/f).exists())
        self.assertEqual(before,{p.relative_to(self.d):cs.digest(p) for p in self.d.rglob('*') if p.is_file()})
        with self.assertRaises(ValueError):retry.stage(self.d,key,'new-pose')

    def test_evidence_digest_is_required(self):
        report=dict(subject='delta',evidence='version1',images={'trial.png':'abc'})
        item=dict(subject='delta',evidence='version1',observation='trial.png',sha256='abc',
                  action='replace',reason='Two upper margins are visible in profile.')
        key=review.decision(self.d,report,item)
        self.assertEqual(item,json.loads((self.d/'decisions'/(key+'.json')).read_text()))
        for change in (dict(sha256='old'),dict(subject='other'),dict(evidence='stale'),
                       dict(reason='  '),dict(action='buy'),dict(pins=[1])):
            with self.assertRaises(ValueError):review.decision(self.d,report,{**item,**change})

    def test_camera_is_independent_of_recipe_age(self):
        bounds=np.array([[-.81,-1.2,-1.5],[.81,.94,.32]])
        def sample(age):
            fit=SimpleNamespace(cfg={'age':age},d=self.d)
            with patch.object(cameras,'bounds',return_value=bounds):return cameras.framing(fit)
        (a,b),(c,d)=sample(.06),sample(.94)
        self.assertEqual(a,c)
        np.testing.assert_array_equal(b,d)



class NativeCache(unittest.TestCase):
    def test_self_contained_compilers_publish_only_complete_files(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        from native_build import shared_object
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'backend.cpp'
            src.touch()
            dest=Path(tmp)/'cache'/'backend.so'
            pending=Barrier(3,timeout=10)
            def compile_private(args,check):
                staged=Path(args[-1])
                self.assertNotEqual(staged,dest)
                self.assertTrue(check)
                staged.write_bytes(b'partial')
                pending.wait()
                self.assertFalse(dest.exists())
                pending.wait()
                staged.write_bytes(b'complete')
            with patch('native_build.subprocess.run',side_effect=compile_private):
                with ThreadPoolExecutor(max_workers=3) as pool:
                    results=list(pool.map(lambda _:shared_object(src,dest,[]),range(3)))
            self.assertEqual(results,[dest]*3)
            self.assertEqual(list(dest.parent.iterdir()),[dest])
            self.assertEqual(dest.read_bytes(),b'complete')

class Measurements(unittest.TestCase):
    def test_ear_release_checks_orientation_and_stretch(self):
        from auricle import stable
        tri=np.array([[0,1,2]])
        before=np.array([[0,0,0],[1,0,0],[0,1,0]],'f')
        self.assertTrue(stable(before,before+.1,tri))
        self.assertFalse(stable(before,before[[0,2,1]],tri))
        self.assertFalse(stable(before,before*2.,tri))
        self.assertFalse(stable(before,before*.41,tri))

    def test_profile_enamel_needs_two_rows_and_discounts_notches(self):
        from profile_bite import gap
        seg=np.zeros((182,265),'B')
        seg[8:86,28:208]=7
        self.assertIsNone(gap(seg,.1))
        seg[90:134,66:74]=3
        self.assertIsNone(gap(seg,.1))
        seg[90:134,65:215]=3
        seg[62:86,90:95]=4
        contact=gap(seg,.1)
        self.assertAlmostEqual(contact['observedMm'],.4)
        self.assertGreater(contact['confidence'],.97)
        # A large open-jaw space cannot constrain a small smile.
        seg[90:127,65:215]=6
        self.assertLess(gap(seg,.1)['confidence'],.35)
        seg[seg==3]=0
        seg[1:5,65:215]=3
        self.assertIsNone(gap(seg,.1))

    def test_hotspot_requires_disagreement_and_chroma_loss(self):
        from socket_glare import recover
        y,x=np.mgrid[:144,:160]
        base=np.full((144,160,3),[179.,122.,93.],'f')
        ring=((x-68)**2+(y-58)**2)<12**2
        spot=((x-84)**2+(y-79)**2)<4**2
        photo=base.copy()
        photo[ring]=[225.,205.,198.]
        photo[spot]=[79.,36.,25.]
        support=np.ones(base.shape[:2],'f')
        delta,wt=recover(photo,base,support,1.)
        self.assertLess(float(delta[58,68,1]),-42.)
        self.assertAlmostEqual(float(np.abs(delta[spot]).max()),0.)
        self.assertLess(float(wt[18,38]),.001)
        shared,_=recover(photo,photo,support,1.)
        self.assertLess(float(abs(shared[58,68]).max()),.01)
        blocked,_=recover(photo,base,support*0.,1.)
        self.assertEqual(float(np.abs(blocked).max()),0.)
        pale=base.copy()
        pale[ring]*=1.37
        fixed,_=recover(pale,base,support,1.)
        self.assertLess(float(abs(fixed[58,68]).max()),.01)

    def test_nasal_falloff_follows_surface_on_thin_wings(self):
        from alar import rim_distance
        # The second strip is spatially close but has no shared edge.
        v=np.array([[0,0,0],[.01,0,0],[.01,.01,0],[0,.01,0]])
        mesh=SimpleNamespace(v=np.vstack([v,v+[0.,0.,.0004]]),
                             f=np.arange(8).reshape((2,4)))
        weight=np.zeros(8)
        weight[0]=1.
        distance=rim_distance(mesh,weight)
        np.testing.assert_allclose(distance[:4],[0.,1.,2.,1.])
        np.testing.assert_allclose(distance[4:],20.)

    def test_nasal_rim_needs_bilateral_observations(self):
        from nostril_fit import reliable
        both=[{'key':k,'sign':i,'side':s,'trust':.9} for i in (-1,1)
              for k,s in [('front',0.),('angle',.5),('profile',1.)]]
        self.assertTrue(reliable(both))
        self.assertFalse(reliable(both[1:]))
        self.assertFalse(reliable(both[:-1]))
        self.assertFalse(reliable([dict(r,trust=.04) for r in both]))

    def test_rim_detects_an_opening_without_fitting_a_blank_patch(self):
        from nostril_fit import COORD,aperture,describe
        x,y=COORD.transpose(2,0,1)
        patch=np.full((*x.shape,3),[179,130,103],dtype='B')
        self.assertIsNone(aperture(patch))
        patch[((x-1.6)/3.3)**2+((y+.55)/1.6)**2<1.]=[35,14,9]
        area,trust=aperture(patch)
        self.assertGreater(trust,.8)
        u,v,w,h,*_=describe(area,1)
        np.testing.assert_allclose([u,v,w,h],[1.6,-.55,6.6,3.2],atol=.51)
        self.assertAlmostEqual(describe(area,-1)[0],-u)

    def test_temple_update_matches_packed_chart_types(self):
        from temple_patch import stabilise
        n=288
        y,x=np.mgrid[:n,:n].astype('f')
        patch=np.full((n,n,3),144.,'f')
        views=patch.copy()
        patch+=18.*np.exp(-(x+y-n)**2/23.)[:,:,None]
        uv=np.array([[0,0],[1,0],[1,1],[0,1]],float)
        tri=np.array([[0,1,2],[0,2,3]])
        points=np.array([[50.,34.,-43.],[64.,34.,-43.],[64.,51.,-43.],[50.,51.,-43.]])
        ns=np.tile([.85,0.,.52],(4,1))
        slope=np.zeros_like(patch)
        slope[:,:,2]=1.
        orm=np.full(patch.shape,[211,149,0],'B')
        bands=np.full(patch.shape,128,'B')
        stabilise(patch,views,np.ones_like(patch),points,ns,uv,tri,bands,slope,orm)
        self.assertTrue(np.all(np.isfinite(slope)))
        self.assertLess(float(patch[n//2,n//2,0]),160.)
        np.testing.assert_array_equal(orm[:,:,0],211)
        np.testing.assert_array_equal(orm[:,:,2],0)

    def test_temple_rejects_a_stretched_edge_only_with_angular_support(self):
        from temple_patch import agreement
        y,x=np.mgrid[:256,:320].astype('f')
        # A directional projection error crossing a genuine pigmentation spot.
        d=x+.71*y-226.
        speck=20.*np.exp(-((x-142.)**2+(y-130.)**2)/20.)
        views=(np.float32([174.,132.,105.])-speck[:,:,None])
        chart=views+23.*np.exp(-d*d/55.)[:,:,None]
        weight=np.ones_like(d)
        np.testing.assert_array_equal(agreement(chart,chart,weight,.52),0.)
        np.testing.assert_array_equal(agreement(chart,views,weight*0.,.52),0.)
        delta=agreement(chart,views,weight,.52)
        self.assertGreater(float(delta[abs(d)<2.].mean()),12.)
        np.testing.assert_allclose(agreement(chart+7.,views+7.,weight,.52),delta,atol=.001)

    @staticmethod
    def mouth():
        labels=np.zeros((140,208),np.uint8)
        labels[10:30,31:171]=1
        labels[30:102,31:171]=6
        labels[102:126,31:171]=2
        labels[30:49,59:145]=7
        labels[82:102,52:152]=3
        return labels

    def test_no_arch_guess_without_two_opposed_rows(self):
        ref=self.mouth()
        for code in (3,7):
            merged=ref.copy()
            merged[(merged==3)|(merged==7)]=code
            pristine=merged.copy()
            result,change=separate_rows(merged)
            self.assertIsNotNone(change)
            np.testing.assert_array_equal(merged,pristine)
            np.testing.assert_array_equal(result,ref)
        one=ref.copy()
        one[one==3]=6
        one[30:49,98:104]=6
        self.assertIsNone(separate_rows(one)[1])
        self.assertIsNone(separate_rows(ref)[1])

    def test_shadowed_enamel_requires_color_and_geometry(self):
        labels=self.mouth()
        labels[labels==7]=5
        rgb=np.array([[0,0,0],[103,49,46],[115,60,55],[174,140,121],[22,9,9],
                      [98,64,49],[77,39,35],[0,0,0]],'B')[labels]
        fixed,change=separate_enamel(labels,rgb)
        self.assertEqual(change['fromLabel'],5)
        self.assertEqual(change['toLabel'],7)
        np.testing.assert_array_equal(fixed,self.mouth())
        self.assertIsNone(separate_enamel(labels,None)[1])
        rgb[labels==5]=[125,50,48]
        self.assertIsNone(separate_enamel(labels,rgb)[1])

    def test_profile_silhouette_does_not_create_teeth(self):
        labels=np.zeros((150,220),'B')
        labels[:,:68]=7
        labels[45:56,60:191]=1
        labels[56:70,65:87]=7
        photo=np.full((*labels.shape,3),255,'B')
        photo[56:70,65:87]=[185,164,132]
        corrected=profile_enamel(labels,photo)
        self.assertEqual(corrected[60,70],7)
        self.assertFalse(np.any(corrected[:,:57]))
        self.assertTrue(np.all(labels[:,:57]==7))

    def test_oblique_mask_keeps_bright_enamel_inside_cheek(self):
        for level in (212,255):
            labels=np.zeros((160,260),'B')
            photo=np.full((*labels.shape,3),[153,76,52],'B')
            photo[:,:80]=level
            labels[:,:83]=7
            labels[65:87,125:221]=7
            photo[65:87,125:221]=255
            labels[74,82:126]=7
            corrected=oblique_enamel(labels,photo)
            self.assertTrue(np.all(corrected[65:87,125:221]==7))
            self.assertFalse(np.any(corrected[:,:90]))
            self.assertTrue(np.all(labels[:,:80]==7))
            np.testing.assert_array_equal(oblique_enamel(corrected,photo),corrected)

    def test_occlusal_plane_needs_independent_posterior_views(self):
        from posterior import solve
        def study(crown,delta,weight=1.):
            return dict(rows=[dict(crown=crown,leverage=.77,errorMm=delta,support=weight)])
        self.assertEqual(solve(1.7,[]),1.7)
        self.assertEqual(solve(1.7,[study(4,-1.),None]),1.7)
        self.assertEqual(solve(1.7,[study(3,-1.),study(3,-1.)]),1.7)
        self.assertEqual(solve(1.7,[study(4,-1.,.1),study(5,-1.,.1)]),1.7)
        self.assertLess(solve(1.7,[study(4,-.78),study(5,-.87),study(5,2.,.22)]),1.1)
        self.assertGreater(solve(1.7,[study(4,.57),study(5,.59)]),2.18)

    def test_jaw_target_needs_a_distributed_observation(self):
        row=[[float(x),-62.,-65.] for x in range(-6,7)]
        obs=dict(upperEdge=-55.,lowerTip=-62.,confidence=.94,regions={'mandible':row})
        self.assertGreater(incisal_support(obs),.9)
        self.assertEqual(incisal_support(dict(obs,upperEdge=-61.)),0.)
        self.assertEqual(incisal_support(dict(obs,regions={'mandible':row[7:]})),0.)
        self.assertEqual(incisal_support(dict(obs,regions={})),0.)

    def test_teeth_remain_registered_when_soft_lip_moves(self):
        f=Fit.__new__(Fit)
        f.v=np.zeros((500,3));f.eye_y=7.;f.eye_z=1.
        f.identity={'oralOriginMm':[0.,-72.,23.]}
        before=f.dental_origin.copy()
        f.v[474]+=[.003,.009,.021]
        np.testing.assert_equal(before,f.dental_origin)
        f.identity=None
        np.testing.assert_equal(f.v[474],f.dental_origin)

    def test_missing_crown_uses_other_view_without_replacing_neighbors(self):
        shapes={(-1,0,False):dict(box=(3,2,43,42)),(1,1,False):dict(box=(43,4,73,39))}
        direct={(-1,0):dict(width=8.5,source='primary')}
        with patch('occlusal.front_shapes',return_value=shapes):result=alternate(None,direct)
        self.assertEqual(result[-1,0]['source'],'primary')
        self.assertIn((1,1),result)
        self.assertNotIn((1,2),result)
        self.assertGreater(result[1,1]['width'],5.)

    def test_light_panel_ignores_occluded_sclera(self):
        rgb=np.zeros((168,168,3),'B')
        self.assertIsNone(source(rgb,[84,84],10,5.6))
        rgb[57:67,98:110]=211
        rgb[40:82,30:40]=255
        data=source(rgb,[84,84],10,5.6)
        np.testing.assert_allclose(data['center'],[1.95,2.25],atol=.06)
        self.assertAlmostEqual(data['area'],1.2)
        self.assertIsNone(source(rgb,[3,3],10,5.6))

    def test_strip_follows_fold_and_removes_only_grouped_shafts(self):
        from lash_strip import clean
        from base import ramp
        y,x=np.indices((153,513),dtype='f')
        fold=44.+9.*np.sin(x/49.)
        value=146.-71.*np.exp(-.5*((y-fold)/3.2)**2)-88.*ramp(93.,123.,y)
        background=np.float32(value[:,:,None]+[37.,0.,-23.])
        for count in (0,1,6,12):
            with self.subTest(count=count):
                img=background.copy()
                for start in range(89,89+count*29,29):
                    tuft=60.*np.exp(-.5*((x-start+.18*y)/1.9)**2)
                    tuft*=ramp(3.,10.,y-fold)*ramp(117.,103.,y)
                    img-=tuft[:,:,None]
                corrected,weight=clean(img)
                if count<2:
                    np.testing.assert_array_equal(corrected,img)
                    self.assertFalse(weight.any())
                else:
                    self.assertLess(np.mean(abs(corrected-background)),.16*np.mean(abs(img-background)))
                    self.assertLess(float(np.max(abs(corrected-img)[abs(y-fold)<4.])),2.)
                    np.testing.assert_array_equal(corrected[125:],img[125:])

    def test_nasal_band_isolated_from_aperture(self):
        from alar_detail import bands
        y,x=np.indices((120,182))
        mask=((x-84)/33.)**2+((y-52)/14.)**2<1.
        smooth=np.full((*mask.shape,3),150,'f')
        for dark in (0.,42.,113.):
            a=smooth.copy()
            a[mask]=dark
            high,mid,_,confidence=bands(a,~mask,7.).transpose(2,0,1)
            self.assertLess(float(np.max(abs(high*confidence))),.003)
            self.assertLess(float(np.max(abs(mid*confidence))),.003)
            self.assertFalse(confidence[mask].any())
        fibre=smooth.copy()
        fibre[(x==64)&(y>75)]=90.
        high,_,_,confidence=bands(fibre,~mask,7.).transpose(2,0,1)
        self.assertGreater(float(confidence[94,64]),.95)
        self.assertLess(float(high[94,64]),-28.)

    def test_taper_excludes_clothing_and_ignores_empty_uv_space(self):
        from throat_detail import native_gate
        target=np.zeros((256,420,3),'f')
        target[:,18:376]=[152.,91.,66.]
        source=np.zeros_like(target)
        source[:,18:376]=[169.,105.,74.]
        q=native_gate(target,source)
        self.assertTrue(np.all(q[:,18:376]>.999))
        self.assertTrue(np.isfinite(q).all())
        for pigment in ([235.,228.,222.],[35.,42.,48.],[81.,156.,126.]):
            with self.subTest(pigment=pigment):
                trial=source.copy()
                trial[:,295:376]=pigment
                q=native_gate(target,trial)
                self.assertLess(float(q[:,295:376].max()),.01)
                self.assertGreater(float(q[:,18:125].min()),.99)
                self.assertLess(float(np.max(abs(np.diff(q[120,18:377])))),.05)

    def test_swept_contact_between_clean_frames(self):
        from swept import contacts
        # The second triangle crosses at t=.0064, well before frame one.
        a=np.array([[-1,-1,0],[1,-1,0],[0,1,0],[-.3,0,-.077],[.3,.5,-.077],[0,.4,-.077]])
        b=a.copy()
        b[3:,2]+=12.
        t=np.array([[0,1,2],[3,4,5]])
        intervals=np.array([[0,0],[0,1],[1,1],[1,0]])
        expected=np.array([False,True,False,True])
        self.assertTrue(np.all(contacts([a,b],t,intervals)==expected[:,None]))
        # Common translation, two near-parallel planes, overlapping boxes.
        c=a+[.32,.42,2.]
        self.assertFalse(contacts([a,c],t,intervals).any())
        # Shared cuts and disjoint coplanar faces are safe.
        a[3:,2]=0.
        a[3:,0]+=.95
        self.assertFalse(contacts([a,a],t,intervals).any())
        self.assertFalse(contacts([a,b],[[0,1,2],[0,4,5]],intervals).any())
        for wrong in ([-1,0],[1,3]):
            with self.assertRaises(ValueError):contacts([a,b],t,[wrong])

    def test_two_surface_sweep_rejects_internal_and_keeps_inter_sheet_hits(self):
        from tongue_path import sweep
        from swept import contacts
        one=np.array([[-1,-1,0],[1,-1,0],[0,1,0]],float)
        blade=np.stack([one-[0.,0.,.9],one+[0.,0.,.05]])
        t=np.array([[0,1,2]])
        wall=np.vstack([one,one+.01*np.array([1.,0.,0.])])
        run=sweep([(blade,t),(np.stack([wall,wall]),np.vstack([t,t+3]))],[[0,1]],margin=3.)
        self.assertTrue(run()[0])
        self.assertFalse(run(np.full((2,3),2.6))[0])
        self.assertTrue(run()[0])
        with self.assertRaisesRegex(ValueError,'partition'):contacts(blade,t,[[0,1]],split=2)

    def test_wet_margin_release_preserves_contact_and_lashes(self):
        from lid_return import support,cushion
        hit=np.zeros(56,bool)
        hit[[4,5,50,51]]=True
        motion=cushion(support(hit,9))
        np.testing.assert_array_equal(motion[[0,6,7,8]],0.)
        np.testing.assert_array_equal(motion[:,[0,26]],0.)
        np.testing.assert_array_equal(motion[:,:,[0,2]],0.)
        self.assertGreater(motion[1,5,1],0.)
        self.assertLess(motion[1,51,1],0.)
        np.testing.assert_array_equal(motion[:,15:39],0.)

    def test_temporal_translation_preserves_thin_neighbouring_rails(self):
        from orbital_balance import pad
        pts=np.array([[11.,1.,7.],[11.03,1.,7.01],[12.,-1.,6.],
                      [-13.,-.3,5.],[28.,-.4,8.],[9.,19.,6.]])
        shift=pad(pts,1.3,.42)
        np.testing.assert_array_equal(shift[3:],0.)
        np.testing.assert_allclose(shift[:3],np.tile([1.3*.42,0.,-1.3],(3,1)))

class CameraCage(unittest.TestCase):
    def test_fitted_pinna_does_not_double_the_neutral_displacement(self):
        from skincam import projection_cage
        base=np.arange(12.).reshape(4,3)
        motion=np.array([[0,.01,0],[.03,0,0],[0,.04,.05],[0,0,0]])
        prior=base.copy()
        prior[-1,0]+=.32
        ears={'east':{'accepted':True}}
        fit=SimpleNamespace(identity={'registration':{'auricle':ears}},v=base+motion,
                            camera_cage=prior.copy(),fitted_offset=motion,fitted_shapes={})
        for supported in (True,False,True):
            ears['east']['accepted']=supported
            baked=projection_cage(fit)
            np.testing.assert_array_equal(baked,(base if supported else prior)+motion)
            baked[:]=0.
            np.testing.assert_array_equal(fit.camera_cage,prior)
            np.testing.assert_array_equal(fit.v,base+motion)
        del fit.fitted_shapes
        fit.v=base
        ears['east']['accepted']=False
        np.testing.assert_array_equal(projection_cage(fit),prior)
        fit.camera_cage=None
        np.testing.assert_array_equal(projection_cage(fit),base)


class LipSurface(unittest.TestCase):
    def test_incisal_edge_follows_the_arch_in_three_dimensions(self):
        from labiodental import arch_edge
        # Two incisors separated at the midline, with a round enamel bevel.
        x=np.r_[np.linspace(-15.,-.5,50),np.linspace(.5,15.,50)]
        teeth=np.vstack([np.c_[x,y+.004*x*x,z-.018*x*x]
                         for y,z in [(0.,0.),(.3,.4),(1.6,1.1)]])
        probes=np.linspace(-10.,10.,11)
        rim=arch_edge(probes,teeth)
        self.assertTrue(np.allclose(rim,rim[::-1]))
        self.assertLess(rim[5,0],.07)
        self.assertGreater(rim[5,1],.27)
        self.assertLess(rim[5,1],.41)
        self.assertTrue(np.allclose(arch_edge(probes,teeth+[0,1.7,-1.23]),rim+[1.7,-1.23]))
        self.assertIsNone(arch_edge(probes,teeth[abs(teeth[:,0])<4]))

    def test_labiodental_safety_does_not_change_raw_measurements(self):
        data={'expressions':{'F':{'mouth':{'aperture':8.}}}}
        measured=dict(target=[8.,5.,3.,5.,7.],frames=[[5.,5.,0.,5.,8.]],coverage=1.)
        index={'glb':'current','metrics':{'F':measured},'contact':{'glb':'other','labiodental':{'samples':15}}}
        notes=[]
        def issue(*args):notes.append(args)
        result=review.motion_notes(data,index,issue)
        self.assertEqual(len(notes),1)
        self.assertIn('lower lip',notes[0][2])
        self.assertEqual(result['F']['errorMm']['lowerEnamel'],-3.)
        self.assertNotIn('labiodental',result['F'])
        index['contact']['glb']='current'
        result=review.motion_notes(data,index,issue)
        self.assertEqual(result['F']['labiodental']['samples'],15)
        self.assertEqual(measured['target'][2],3.)

    def test_tongue_roll_needs_repeatable_bilateral_slope(self):
        from tongue import roll_evidence
        x=np.linspace(-16.,16.,31)
        m=dict(regions={'tongue':np.c_[x,0*x,0*x-8.]},confidence=.92,tongueFraction=.31)
        f=SimpleNamespace(studies={k:{'mouth':m} for k in ('A','jaw','laugh')})
        v,u=np.mgrid[:110,:240]
        nx=np.clip((u-120)/93.,-.89,.89)
        n=np.stack([nx,np.full_like(nx,.15),np.sqrt(1.-nx**2-.15**2)],-1).astype('f')
        straight=n.copy()
        straight[:,:,0]=0
        def block(fit,k):
            return n if k in reliable else straight,None,lambda xy:xy*[6.,-6.]+[120,15]
        with patch('oral_fields.panel',side_effect=block):
            reliable={'A'}
            self.assertFalse(roll_evidence(f)['shape'])
            reliable={'A','jaw'}
            score=roll_evidence(f)
            self.assertEqual(len(score['observations']),2)
            self.assertGreater(score['shape'][-1][1],.75)

    def test_frontal_bite_keeps_real_gaps_and_profile_constraints(self):
        from front_bite import refine
        hi=np.array([[-17,0,0],[17,0,0],[17,9,0],[-17,9,0.]])
        lo=hi*[1,-1,1]+[0,.25,-2]
        mesh=SimpleNamespace(v=np.vstack([hi,lo])*.01,f=np.array([[0,1,2,3],[7,6,5,4]]),
            shapes={'jawOpen':np.vstack([np.zeros((4,3)),np.ones((4,3))])})
        m=dict(width=40.,left=-20.,right=20.,confidence=.94,exposure=6.,
               upperEdge=0.,lowerTip=-.1,lips=[np.full(41,k) for k in (8,6,-3,-5)])
        f=SimpleNamespace(cfg={},dental_origin=np.zeros(3),eye_y=0.,eye_z=0.,
                          studies={'gentle':{'mouth':m}})
        def photo(fit,shot,x,y):
            tone=np.full((len(y),len(x),3),187.)
            if shadow:tone[(y<0)&(y>-1.6)]=12.
            return tone
        pose={'__gentle':(.12,.068)}
        with patch('front_bite.face_patch',side_effect=photo):
            shadow=False
            revised,record=refine(f,mesh,pose,{})
            self.assertLess(revised['__gentle'][1],.035)
            self.assertGreaterEqual(revised['__gentle'][1],0.)
            self.assertLess(record['gentle']['penalty'],record['gentle']['initialPenalty'])
            self.assertEqual(refine(f,mesh,pose,{'gentle':1}), (pose,{}))
            shadow=True
            self.assertEqual(refine(f,mesh,pose,{}),(pose,{}))

    def test_speech_fallback_requires_uncertain_and_sparse_support(self):
        from vermilion import voice_fallback
        albedo=np.zeros((64,64,4),'B')
        normal=np.zeros_like(albedo)
        self.assertFalse(voice_fallback(.92,albedo,normal))
        albedo[20:40,18:36,3]=normal[20:40,18:36,3]=65
        self.assertFalse(voice_fallback(.51,albedo,normal))
        albedo[:]=0
        self.assertTrue(voice_fallback(.48,albedo,normal))
        self.assertFalse(albedo.any() or normal[:,:,3].any())
        self.assertTrue(np.all(normal[:,:,:3]==[128,128,255]))

    def test_rounded_flanks_seal_without_erasing_opening(self):
        from narrow_vowel import flanks
        grid=np.linspace(-20,20,41)
        arc=np.maximum(0,1-(grid/6.5)**2)
        m=dict(width=40.,left=-20.,right=20.,confidence=.94,aperture=4.,
               lips=[arc*3,arc*2,-arc*2,-arc*3])
        lines=[]
        rolls=[]
        for sign,n in [(1,49),(-1,29)]:
            j,x=np.meshgrid(np.arange(13),np.linspace(-20.,20.,n),indexing='ij')
            y=(np.interp(x,grid,2*arc)+.1+.08*(j-3)**2)*sign
            rolls.append(np.arange(j.size).reshape(j.shape)+sum(len(a) for a in lines))
            lines.append(np.stack((x,y,.6*j),axis=2).reshape(-1,3))
        p=np.vstack(lines)
        result=flanks(p,rolls,m)
        np.testing.assert_array_equal(result[:,::2],p[:,::2])
        np.testing.assert_array_equal(result[abs(p[:,0])<4],p[abs(p[:,0])<4])
        x=np.linspace(12.,15.,30)
        upper,lower=[np.interp(x,p[r[3],0],result[r[3],1]) for r in rolls]
        self.assertTrue(np.all(upper>lower))
        self.assertLess(float(np.max(upper-lower)),.055)
        self.assertIs(flanks(p,rolls,dict(m,confidence=.15)),p)

    def test_biting_tables_leave_an_inward_fissure_and_closed_perimeter(self):
        from dentition import biting_profile
        for side in (-1,1):
            for wear in (.05,.86):
                p=biting_profile(5,side,wear)
                # Cheek/cervical turn and occlusal run cross only at their ends.
                self.assertTrue((np.diff(p[:7,0])<0).all())
                self.assertTrue((np.diff(p[7:,0])>0).all())
                self.assertLess(p[7:,1].max(),p[:7,1].min())
                self.assertGreater(p[14,1],max(p[11,1],p[17,1]))
                np.testing.assert_allclose(np.ptp(p,axis=0),[1.,1.])

    def test_missing_lower_row_needs_three_agreeing_signals(self):
        from oral_labels import lower_rim
        lab=np.zeros((90,470),'B')
        lab[10:61,167:303]=4
        lab[61:80,156:312]=2
        y,x=np.indices(lab.shape)
        highlight=(x>193)&(x<277)&(y>=35)&(y<=39)
        tooth=(x>193)&(x<277)&(y>=35)&(y<=60)
        photo=np.repeat(np.where(tooth,15,2).astype('B')[:,:,None],3,axis=2)
        depth=np.zeros_like(photo)
        depth[:,:,0]=np.where(tooth,215,253)
        normal=np.full_like(photo,128)
        normal[highlight,1]=238
        a,log=lower_rim(lab,photo,normal,depth)
        self.assertEqual(log['fromLabel'],4)
        self.assertEqual(log['toLabel'],3)
        self.assertFalse((lab==3).any())
        self.assertTrue(np.all(tooth[a==3]))
        for signals in ((0*photo,normal,depth),(photo,None,None),(photo,normal,depth*0),
                        (photo,normal*0,depth)):
            b,report=lower_rim(lab,*signals)
            self.assertIsNone(report)
            np.testing.assert_array_equal(lab,b)

    def test_hidden_upper_edge_bounds_camera_registration(self):
        from crown_study import register
        poses={k:{'mouth':{'upperEdge':-61.}} for k in ('full','gentle','E')}
        m=dict(upperEdge=None,confidence=.95,aperture=4.2,lowerTip=-62.8,
               regions={'mandible':[[x,-62.8,-63.9] for x in range(-4,5)]},
               lips=np.tile(np.array([[-56.],[-60.],[-64.2],[-70.]]),(1,41)))
        poses['U']=dict(mouth=m,matrix=[[1,0],[0,-1],[0,0]])
        register(poses)
        self.assertTrue(m['upperOccluded'])
        self.assertLessEqual(m['lips'][1][20],-61.)
        self.assertAlmostEqual(m['lips'][1][20]-m['lips'][2][20],4.2)
        self.assertAlmostEqual(m['lowerTip']-poses['U']['mouthMatrix'][2][1],-62.8)
        self.assertEqual(poses['U']['matrix'][2],[0,0])

    def test_speaking_row_keeps_native_texel_centres(self):
        from vermilion import pack
        tiles=[np.arange(32*32,dtype=int).reshape(32,32)+i*1024 for i in range(16)]
        t=pack(tiles)
        self.assertEqual(t.shape,(80,128))
        np.testing.assert_array_equal(t[:64],pack(tiles[:8]))
        for i,s in enumerate(tiles[8:]):
            np.testing.assert_array_equal(t[64:,16*i:16*(i+1)],s[10:26,8:24])
        with self.assertRaises(ValueError):pack(tiles[:-1])

    def test_wet_loops_stay_identical(self):
        from conform import islands
        from base import subset
        from lip_seal import margins
        f,t,tag=islands()
        ids,_,q,_=subset(f,t,tag==0)
        a,b=margins(ids,q,False)
        top,bottom=margins(ids,q,False,band=True)
        for arc,strip in ((a,top),(b,bottom)):
            np.testing.assert_array_equal(arc,strip[3])
        np.testing.assert_array_equal(top[:,[0,-1]],bottom[:,[0,-1]])

    def test_guard_ignores_split_and_uncertain_openings(self):
        from narrow_vowel import contour
        lips=np.zeros((4,41))
        lips[1,14:26]=1.
        m=dict(width=39.,confidence=.9,aperture=1.5,lips=lips,left=-20.,right=19.)
        self.assertIsNotNone(contour(m))
        self.assertIsNone(contour(dict(m,confidence=.15)))
        lips[1,20]=0.
        self.assertIsNone(contour(m))
        lips[1]=0.
        self.assertIsNone(contour(m))

class MovingCheek(unittest.TestCase):
    def test_find_far_cheek_reject_empty_and_textured_background(self):
        from cheek_contour import trace
        # A camera with 4 px/mm and a vertical image origin at mid-height.
        matrix=np.array([[.25,0],[0,-.25],[-70.,24.]])
        levels=np.arange(-15.,16.)
        photo=np.full((192,400,3),234,'B')
        self.assertIsNone(trace(photo,matrix,levels))
        photo[:,168:]=[138,74,45]
        edge,valid=trace(photo,matrix,levels)
        self.assertTrue(valid.all())
        np.testing.assert_allclose(edge,28.,atol=.4)
        photo[:,:160]=np.random.default_rng(1).integers(0,255,(192,160,3),dtype='B')
        self.assertIsNone(trace(photo,matrix,levels))

    def test_visible_cheek_switches_to_projecting_nose(self):
        from cheek_contour import scanlines
        from scipy import sparse
        # A triangular narrow nose occludes a regular cheek in the middle.
        # Only the cheek has an active displacement basis.
        cheek=np.array([[-45.,-8.,0.],[-45.,8.,0.],[-35.,0.,0.]])
        nose=np.array([[-4.,-4.,0.],[-4.,4.,0.],[-4.,0.,60.]])
        p=np.vstack([cheek,nose])
        wall=(np.arange(6),sparse.eye(6,format='csr'),np.arange(6).reshape(2,3))
        R=np.array([1.,0.,-1.])/np.sqrt(2.)
        motion=np.tile([0.,0.,1.],(6,1))
        axis=np.r_[np.ones(3),np.zeros(3)][:,None]
        edge,side=scanlines(wall,p,np.array([-5.,0.,5.]),R,axis,motion)
        np.testing.assert_array_equal(side,[45.,4.,45.])
        np.testing.assert_allclose(edge([1.])-edge([0.]),[1/np.sqrt(2.),0.,1/np.sqrt(2.)])

    def test_dental_silhouette_rejects_protrusion_and_ignores_single_fragments(self):
        from check_cheeks import clearance,RATE
        skin=np.full((30,144),-10000.)
        enamel=skin.copy()
        gingiva=skin.copy()
        skin[:,34:]=1.
        self.assertIsNone(clearance(skin,enamel,gingiva))
        enamel[12:22,34+RATE:66]=3.
        enamel[12,17:34+RATE]=3.
        self.assertEqual(clearance(skin,enamel,gingiva),1.)
        enamel[13:17,34-RATE:34+RATE]=3.
        self.assertEqual(clearance(skin,enamel,gingiva),-1.)
        gingiva[:,:]=4.
        self.assertIsNone(clearance(skin,enamel,gingiva))

    def test_alar_roll_relative_to_neutral(self):
        from alar_motion import target
        a=np.array([0.,0.,7.,3.,0.,0.,16.,1.4,1.9,.2])
        b=dict(trust=1.,visible=a,target=a,contrast=.92)
        np.testing.assert_allclose(target(b,b),a)
        self.assertIsNone(target(b,dict(b,trust=.03)))
        # A diffuse shadow doubles in width without a corresponding
        # expansion of the measured passage.
        obs=a.copy()
        obs[2]*=2.
        obs[6]*=1.6
        desired=target(b,dict(b,contrast=.66,target=obs))
        self.assertLess(desired[6],a[6])
        self.assertGreater(desired[6],.5*a[6])
        np.testing.assert_allclose(b['visible'],a)


class SkinResponse(unittest.TestCase):
    def test_ambient_occluder_distance(self):
        from tissue_transport import obscurance
        # The sample is at the origin. A large plate above it intercepts
        # the same set of rays at all three distances.
        def evaluate(z):
            v=np.array([[0,0,0],[-100,-100,z],[100,-100,z],[100,100,z],[-100,100,z]],float)
            n=np.tile([0.,0.,1.],(len(v),1))
            return obscurance(v,n,np.array([[1,2,3],[1,3,4]]))[0]
        near=evaluate(2.)
        mid=evaluate(13.)
        np.testing.assert_array_equal(evaluate(43.),[0,0])
        self.assertGreater(near[0],near[1])
        self.assertGreater(near[1],.6)
        self.assertGreater(mid[0],.1)
        self.assertEqual(mid[1],0.)
        np.testing.assert_array_equal(near,evaluate(2.))

    def test_perioral_band_protects_lip_and_occlusions(self):
        from perioral_light import NeutralBand
        with tempfile.TemporaryDirectory() as d:
            y,x=np.indices((96,96))
            ok=np.ones_like(y,dtype=bool)
            band=NeutralBand(Path(d)/'absent.jpg',None)
            tones=np.zeros((ok.sum(),3),'f')+90.
            args=(tones,ok,(x[ok]<80).astype('f'),y[ok]-62.,(x[ok]-48.)/48.,y[ok]>6)
            band.transfer(*args)
            self.assertTrue((tones==90).all())
            band.rgb=tones.copy()+16.
            band.transfer(*args)
            self.assertGreater(tones.reshape(96,96,3)[38,48,1],100.)
            np.testing.assert_array_equal(tones[(y[ok]>62)|(x[ok]>=80)|(y[ok]<6)],90.)

    def test_curvature_of_sphere_in_mm(self):
        from tissue_transport import curvature
        v=np.vstack((np.eye(3),-np.eye(3)))
        triangles=np.array([[a,b,c] for a in (0,3) for b in (1,4) for c in (2,5)])
        np.testing.assert_allclose(curvature(v*12,v,triangles),1/12)
        np.testing.assert_allclose(curvature(v*17,-v,triangles),-1/17)

    def test_globe_blocks_eyelid_transmission(self):
        from tissue_transport import orbit_clearance
        eyes=np.array([[-32.,0,0],[32.,0,0]])
        p=np.array([[-32,0,12],[32.,-3,13.],[78.,-15.,-82.],[32.,0,20.]])
        gate=orbit_clearance(p,eyes)
        np.testing.assert_allclose(gate[:3],[0,0,1])
        self.assertTrue(0<gate[3]<1)
        np.testing.assert_allclose(gate,orbit_clearance(p*.84,eyes*.84))

    def test_plate_centres_from_anonymous_mesh(self):
        from tissue_plate import camera
        eyes=np.array([[-.032,0,0],[.032,0,0]])
        positions=np.array([[.079,y,-.082] for y in np.linspace(-.044,.021,25)])
        samples=np.ones((len(positions),2))*.3
        self.assertFalse(camera(positions,samples*0,eyes))
        view=camera(positions,samples,eyes)['transmission']
        self.assertAlmostEqual(view['offset'][0],.079)
        self.assertAlmostEqual(view['offset'][1],-.0115)
        self.assertGreater(view['height'],.08)


class SmileContrast(unittest.TestCase):
    def test_tracker_prefers_faint_continuation_over_inner_mouth(self):
        from smile_turn import select
        u=np.arange(-130,131)*.1
        h=np.linspace(-12.,14.,126)
        ridge=.53+.41*np.sin(h*.23)
        sample=-.24*np.exp(-((u-ridge[:,None])/.55)**2)
        sample-=1.4*np.exp(-((u+4.2)/.97)**2)
        traced=select(sample,u,h,span=5.3)
        self.assertLess(float(np.median(abs(traced-ridge))),.08)
        self.assertGreater(float(traced.min()),0.)

    def test_cross_sections_measure_contrast_independently_of_exposure(self):
        from smile_turn import peaks
        band=-.35*np.exp(-((np.arange(-60,61)*.1)/1.8)**2)
        profile=np.tile(band,(72,1))
        a=peaks(profile)
        np.testing.assert_allclose(a,peaks(profile+.38),atol=1.e-6)
        self.assertTrue(np.all(a[:,0]<a[:,1]))
        self.assertTrue(np.all(a[:,1]<a[:,2]))

    def test_existing_texels_take_precedence_over_the_optional_strip(self):
        from smile_turn import apply
        track=np.full((256,256,4),128,dtype='B')
        track[47,128,3]=37
        before=track.copy()
        self.assertEqual(apply(None,None,track),{})
        np.testing.assert_array_equal(track,before)


class EyeMeasurements(unittest.TestCase):
    def test_signed_fold_prefers_a_line_over_a_freckle(self):
        from orbital_folds import furrows
        y,x=np.indices((141,141))-70
        def test(offset):
            grey=np.uint8(170+offset)
            return furrows(np.repeat(grey[:,:,None],3,axis=2),np.diag([.1,-.1]))
        self.assertLess(float(abs(test(0.*y)).max()),1.e-5)
        line=np.exp(-.5*(y/2.5)**2)
        dark=test(-40.*line)[70,70]
        spot=test(-40.*line*line.T)[70,70]
        self.assertTrue(np.all(dark<4.*spot))
        self.assertTrue(np.all(test(40.*line)[70,70]>0))

    def test_lash_drape_requires_support_and_respects_the_root(self):
        from lash_angle import drape
        x=np.linspace(-9.,18.,80)
        u=np.linspace(0.,1.,len(x))
        size=np.full(len(x),.055)
        score=lambda v:drape(SimpleNamespace(fanStudies=v),1,x,u,size)
        self.assertFalse(score({}).any())
        strong=score({1:{'west':dict(extent=1.6,lower=.24)}})
        faint=score({1:{'west':dict(extent=.7,lower=.01)}})
        self.assertFalse(strong[(x<1.)|(x>16.)].any())
        self.assertGreater(strong.sum(),faint.sum())
        self.assertLessEqual(strong.max(),.51)

    def test_partial_profile_is_uncertain(self):
        from lateral_arc import target,sample_span,Z
        blank=np.zeros((16*16,20*16),bool)
        self.assertIsNone(target(blank))
        self.assertIsNone(sample_span(blank,np.arange(30),16))
        blank[81:143,138:169]=True
        self.assertIsNone(target(blank))
        blank[81:143,90:210]=True
        edge=target(blank)
        self.assertEqual(edge.shape,(2,len(Z)))
        self.assertTrue(np.all(edge[0]>=edge[1]))
        np.testing.assert_allclose(edge[:,16],[47/16,-14/16],atol=.07)

    def test_motion_corrects_forward_bulge_and_keeps_rest(self):
        from lid_slide import slide
        p=np.zeros((23,56,3))
        p[:,:,2]=10.
        np.testing.assert_array_equal(slide(p,p),0.)
        np.testing.assert_array_equal(slide(p,p-[0.,0.,1.]),0.)
        relief=slide(p,p+[0.,0.,3.])
        self.assertGreater(relief.min(),-1.6)
        self.assertLess(relief[2,0],-1.)
        self.assertFalse(relief[-1].any())

    def test_closure_measures_the_actual_strip_between_unequal_arcs(self):
        from check_eyes import lid_separation
        upper=np.array([[0.,0.,0.],[8.,.0007,0.],[17.,.0007,0.],[25.,0.,0.]])
        lower=np.array([[21.,-.0007,0.],[8.,-.0007,0.],[4.,-.0007,0.]])
        ring=np.vstack([upper,lower])
        peak,area=lid_separation(ring)
        self.assertAlmostEqual(peak,.0014,6)
        self.assertLess(area,.036)
        for q in (ring[::-1],np.roll(ring,3,axis=0)):
            np.testing.assert_allclose(lid_separation(q),[peak,area],atol=1.e-6)
        ring[-2,1]-=.1
        self.assertGreater(lid_separation(ring)[0],.09)
        self.assertGreater(lid_separation(ring)[1],.2)

    def test_closure_reraster_rejects_a_real_hole_at_both_pitches(self):
        from check_eyes import closed_coverage
        q=np.array([[0,1,2],[0,2,3]])
        def patch(y0,y1,z):return np.array([[-8.,y0,z],[8.,y0,z],[8.,y1,z],[-8.,y1,z]])
        cap=patch(-2.,2.,0.)
        def slit(height,rate):
            cover=np.vstack([patch(-3.,-height*.5,1.),patch(height*.5,3.,1.)])
            return closed_coverage(cap,q,cover,np.vstack([q,q+4]),np.eye(3),rate)
        for rate in (31,32):
            self.assertGreater(slit(.11,rate),.20)
            self.assertLess(slit(0.,rate),.20)

    def test_far_silhouette_reveals_local_notch(self):
        from lid_edge import lateral_width
        rate=14
        y,x=np.mgrid[-8*rate:8*rate+1,0:18*rate+1]/float(rate)
        cap=np.where(x<8,1.,-1.e5)
        rest=np.where(x<11,2.,-1.e5)
        notch=np.where(x<11-1.4*np.exp(-.5*(y/.41)**2),2.,-1.e5)
        a,b=[lateral_width(surface,cap,rate) for surface in (rest,notch)]
        self.assertLess(abs(a[0]),1.e-6)
        self.assertGreater(b[0],.95)
        self.assertAlmostEqual(a[4],b[4])

    def test_window_metric_is_stable_and_ignores_the_backdrop(self):
        from eye_stats import stats
        frame=np.full((640,512,3),125,'B')
        flat=stats(frame,'front')
        self.assertLess(flat.max(),1.e-6)
        frame[:28]=0
        np.testing.assert_allclose(stats(frame,'front'),flat)
        frame[288:290,390:419]=31
        self.assertGreater(stats(frame,'front')[0,1],.1)
        with self.assertRaises(ValueError):stats(frame,'profile')


class PublishedEvidence(unittest.TestCase):
    def test_motion_requires_complete_paths(self):
        from proof_manifest import audit_motion
        arc=dict(intervals=37,flagged=0)
        edge=dict(notchMm=.42,slope=.65,minOffsetMm=.4,maxOffsetMm=1.5,visibleMm2=7.1)
        poses=('neutral','closedSmile','gentle','full','laugh','stretch','anger','surprise')
        seam=dict(maxGapMm=.0014,stripMm2=.052)
        closures={s:dict.fromkeys(['@1.0','eyeLookDown@1.0','eyeLookOut@1.0','wink.full.'+s+'.1'],seam)
                  for s in ('Left','Right')}
        tangent={s:{p:{a:edge for a in ('43','47','51')} for p in poses} for s in ('Left','Right')}
        f=dict(samples=15,medianGapMm=.35,lowerMm=.01,upperMm=5.1,inspect=False)
        motion=dict(intervals=80,flagged=0,study=f,clip=[dict(f,seconds=t) for t in (1.74,3.12)])
        from corner_check import ANGLES,POSES,TRANSITIONS,LINING_TRACKS,pressure_paths
        pressure=pressure_paths()
        self.assertEqual(len(pressure),93)
        sweep=dict(steps=37,flagged=0,byPath=dict.fromkeys(pressure,37),
                   intervals=37*len(pressure),paths=len(pressure))
        angles=sorted(s*a for s in (-1,1) for a in ANGLES)
        keys=set(POSES)|{k+str(i) for k in TRANSITIONS for i in range(1,25)}
        cell=dict(islandMm2=0.,reversalMm=0.,gapMm=[1.]*8,riseMm=[0.]*8,
                  backing=dict(open=True,nearestMm=3.,centralMm=4.,skyMm2=2.,upperNotchMm=0.,lowerNotchMm=.4,
                               tipMm=2.4,tipAreaMm2=8.5,tipSkyMm2=.05))
        cell['nearSide']=cell['backing'].copy()
        corners=dict(maxSplitMm=0.,failures=[],yawDegrees=angles,insetsMm=list(range(1,9)),
                     seam=dict(vertices=76,splitBoundMm=0.),
                     samples=len(angles)*len(keys),byPose={k:{str(a):cell for a in angles} for k in keys})
        folds={k:dict(triangles=300,vertices=100,intervals=53*len(names),samples=14,
                      paths=sorted(names),byPath=dict.fromkeys(names,53),
                      sides=dict(left=50,right=50),flagged=0) for k,names in LINING_TRACKS.items()}
        lining=dict(steps=53,controls=folds,mode='fitted',flagged=0)
        spread=folds['E']
        blade=spread['blade']=dict(triangles=300,flagged=0,intervals=spread['intervals'],
                                   samples=spread['samples'])
        data={'contacts':dict(proximal={'intersections':[]},sweptTongue=arc.copy(),labiodental=motion,sweptLining=lining),
              'eye-coverage':dict(swept={k:arc.copy() for k in ('Left','Right')},tangent=tangent,closure=closures),
              'surface':dict(sweptSpeech=sweep),
              'occlusion':dict(projectedOverlapMm2=0,tongueOverEnamelMm2=0,corners=corners,
                      cheeks=dict(angleDeg=47,samples=12,failures=[],byPoseMm={
                          'fit.full':[3.,2.8],'fit.laugh':[2.9,3.8],'fit.stretch':[3.,3.2]}))}
        for d in data.values():d.update(glb='target',lod=0)
        def run():return audit_motion(data,'target',0,False)
        self.assertEqual(run(),dict(lids=74,tongue=37,speech=3441,labiodental=80))
        for d,k,v in [(data['contacts'],'glb','old'),(data['contacts'],'lod',1),
                    (data['contacts']['proximal'],'intersections',['pair']),
                    (data['contacts'],'sweptLining',{}),(lining,'controls',{}),(lining,'flagged',1),
                    (blade,'triangles',0),(blade,'flagged',1),(blade,'intervals',5),(blade,'samples',0),
                    (sweep,'steps',24),(sweep,'paths',18),(sweep,'intervals',37),
                    (sweep['byPath'],'M.pucker',0),(sweep,'flagged',1),
                    (folds['jaw'],'paths',[]),(folds['hinge'],'samples',0),(folds['jaw'],'vertices',0),
                    (folds['jaw']['byPath'],'hinge.jaw',1),(folds['hinge'],'flagged',1),
                    (folds['laugh']['byPath'],'laugh.stretch',2),(folds['stretch']['byPath'],'Stretch.15',0),
                    (folds['A']['byPath'],'A.surprise',1),(folds['A']['byPath'],'Speech.15',0),
                    (folds['A']['byPath'],'Reel.30',0),(folds['A'],'samples',0),
                    (folds['E']['byPath'],'E',1),(folds['E']['byPath'],'E.neutral',1),
                    (folds['E']['byPath'],'E.laugh',0),(folds['E']['byPath'],'Speech.30',0),
                    (folds['E']['byPath'],'hinge.E',0),(folds['E'],'flagged',1),
                    (cell['backing'],'tipSkyMm2',2.),(cell['backing'],'tipMm',1.2),
                    (cell['nearSide'],'tipSkyMm2',2.),(cell['nearSide'],'centralMm',.5),
                    (folds['jaw']['sides'],'left',14),(lining,'steps',8),(cell['backing'],'centralMm',.2),
                    (cell['backing'],'upperNotchMm',-1.),(cell['backing'],'lowerNotchMm',np.nan),
                    (data['eye-coverage']['swept']['Left'],'flagged',1),
                    (seam,'maxGapMm',.012),(seam,'stripMm2',.4),(closures,'Left',{}),
                    (edge,'slope',np.nan),(tangent['Right']['laugh'],'47',{}),
                    (data['occlusion'],'tongueOverEnamelMm2',.01),
                    (corners,'failures',['fit.full']),(cell,'unbackedMm2',1.),
                    (corners,'yawDegrees',[47]),(cell,'gapMm',[]),(corners,'maxSplitMm',.2),
                    (corners['byPose']['smile.5'],'-90',{}),
                    (corners['byPose']['sweep.M.19'],'90',{}),
                    (corners['byPose']['sweep.pucker.14'],'-90',{}),
                    (corners['byPose']['speech15'],'-88',{}),
                    (data['occlusion']['cheeks'],'failures',['fit.laugh']),
                    (data['occlusion']['cheeks'],'angleDeg',19),
                    (data['occlusion']['cheeks']['byPoseMm'],'fit.full',[0.,2.]),
                    (data['contacts'],'labiodental',{}),(motion,'clip',[]),(motion,'flagged',1),
                    (motion,'intervals',12),(f,'medianGapMm',2.),(motion['clip'][0],'lowerMm',3.),
                    (data['contacts'],'sweptTongue',{}),(data['surface'],'sweptSpeech',{})]:
            with patch.dict(d,{k:v}),self.assertRaises(ValueError):run()

    def test_playback_rejects_replaced_mesh(self):
        from proof_manifest import audit_playback
        film=dict(meshSHA256={'test':'target'},debug='Beauty',mode='Reel',frames=576,fps=30)
        clay=dict(film,debug='Clay')
        sample=dict(seconds=19.2,warmSeconds=2,level=0,glb='target',orbitKey=True,width=1920,height=1080,
                    frames=1152,renderedFrames=1152,uniqueKeyAngles=338,minIndexedDraws=8,
                    actions=['Idle','Blink','Smile','Frown','Speech','Compress','Stretch'])
        def run():audit_playback('test','target',sample,film,clay)
        run()
        for d,k,v in [(sample,'glb','old'),(sample,'level',1),(sample,'seconds',1),
                      (sample,'actions',['Idle']),(sample,'uniqueKeyAngles',3),(sample,'renderedFrames',0),
                      (film,'meshSHA256',{}),(clay,'meshSHA256',{'test':'old'})]:
            with patch.dict(d,{k:v}),self.assertRaises(ValueError):run()


class CastShadowChecks(unittest.TestCase):
    def test_distinguishes_hard_shadow_ring_from_soft_transition(self):
        from shadow_edges import measure
        from shadow_review import shots,flags
        pitch=6.
        x=(np.arange(192)-96)/pitch
        clear=np.full((192,192,3),174,dtype='f')
        mask=np.ones(clear.shape[:2],dtype=bool)
        def trial(weight):
            frame=clear-32.*weight[None,:,None]
            sample=measure(frame,clear,mask,pitch)
            return flags({key:sample for key in shots()})
        self.assertTrue(trial(x>0))
        self.assertFalse(trial(.5+.5*np.tanh(x/4)))
        self.assertTrue(trial(np.zeros_like(x)))
        self.assertTrue(flags({}))


if __name__=='__main__':unittest.main()

