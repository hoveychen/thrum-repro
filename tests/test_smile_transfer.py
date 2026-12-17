"""An opening can bound a prediction without becoming a smile observation."""
from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from compact_fit import TEMPLATE,REAL,digest,read_prior,targets
from smile_transfer import support,limit
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from inspect_smile import opening,trace


class SmileMeasurement(unittest.TestCase):
    def test_subpixel_seams_and_disconnected_fragments_do_not_inflate_width(self):
        z=np.full((120,220),-10000.)
        fields={k:z.copy() for k in ('Teeth','Gingiva','Tongue','Mouth')}
        fields['Face']=np.full_like(z,1.)
        fields['Mouth'][30:50,70:150]=2.
        fields['Mouth'][40,15:151]=2.
        fields['Teeth'][35:50,80:140]=3.
        fields['Gingiva'][30:39,80:140]=2.5
        fields['Teeth'][70:90,14:34]=3.
        result=opening(fields,10)
        self.assertEqual(result['visibleWidthMm'],8.)
        self.assertEqual(result['centreMm'],2.)
        self.assertEqual(result['Teeth']['areaMm2'],9.)
        self.assertEqual(result['Gingiva']['areaMm2'],3.)
        self.assertGreater(result['unfilteredMm2'],result['visibleMm2'])
        fields['Face'][:]=4.
        self.assertEqual(opening(fields,10)['visibleWidthMm'],0.)

    def test_measurement_tracks_both_corners_and_their_seal(self):
        ends=np.asarray([[-22.,1.,0.],[0.,0.,0.],[22.,1.,0.]]*2)
        deltas=np.asarray([[-4.,4.,0.],[0.,5.,0.],[5.,4.,0.],
                           [-4.,4.,0.],[0.,-3.,0.],[5.,4.,0.]])
        info=dict(rest=ends.flatten().tolist(),split=3,deltas=dict(test=deltas.flatten().tolist()))
        a=trace(info,{'test':.5})
        self.assertEqual(a['widthMm'],48.5)
        self.assertEqual(a['splitMm'],0.)
        self.assertEqual(a['wetGapMm'],4.)
        self.assertEqual(a['upperArcMm'],.5)
        self.assertEqual(trace(info,{})['widthMm'],44.)


class SmileTransfer(unittest.TestCase):
    def fit(self,outer=5.,inner=6.,lift=4.,alignment=.4,anchor=-63.):
        def sample(opened):
            width=50.+outer*opened
            raw=46.+inner*opened
            lm=np.zeros((478,2))
            lm[[61,291],0]=[-width/2,width/2]
            lm[[78,308],0]=[-raw/2,raw/2]
            lm[13,1]=anchor+opened*lift
            t=1.-np.linspace(-1.,1.,41)**2
            top=anchor+t*opened*lift
            bottom=anchor-t*opened*10.
            lips=np.array([top+t*6.,top,bottom,bottom-t*8.])
            span=raw if opened else width
            m=dict(width=span,aperture=top[20]-bottom[20],left=-span/2,right=span/2,lips=lips.tolist())
            if opened:
                m.update(cornerInsetMm=[(width-raw)/2]*2,pairedEnamel=dict(confidence=.95,
                    bands=dict(maxilla=dict(yMm=[anchor+lift-1.,anchor+lift-8.]))))
            return dict(mouth=m,alignmentMm=alignment,landmarks=lm)
        return SimpleNamespace(identity=dict(captureMode='compact',priorSha256=digest(TEMPLATE)),
                studies={k:sample(k=='stretch') for k in REAL})

    def test_limit_within_the_two_corresponding_tracks_and_registration(self):
        fit=self.fit()
        bounds=support(fit.studies,read_prior()['motion'])
        self.assertAlmostEqual(bounds['widthMm'],56.8)
        prior=read_prior()['motion']['full']
        self.assertAlmostEqual(bounds['upperRatio'],4.4/prior['lips'][1][20])
        # Moving the coordinate origin cannot affect relative travel.
        shifted=support(self.fit(anchor=-79.).studies,read_prior()['motion'])
        self.assertAlmostEqual(bounds['upperRatio'],shifted['upperRatio'])
        self.assertAlmostEqual(bounds['widthMm'],shifted['widthMm'])
        large=support(self.fit(outer=16.,inner=14.,lift=11.).studies,read_prior()['motion'])
        b,c=np.linspace(0.,2.,41),-np.linspace(0.,3.,41)
        width,upper,lower=limit(large,60.,b,c,np.zeros(41))
        self.assertEqual(width,60.)
        self.assertIs(upper,b)
        self.assertIs(lower,c)

    def test_noise_and_missing_or_conflicting_evidence_abstain(self):
        cases=[self.fit(alignment=3.),self.fit(outer=.6),self.fit(inner=-2.),self.fit(lift=.2)]
        for mutate in [
                lambda f:f.update(prior=True),
                lambda f:f.update(alignmentMm=np.nan),
                lambda f:f['mouth'].pop('cornerInsetMm'),
                lambda f:f['mouth'].pop('pairedEnamel'),
                lambda f:f['mouth']['pairedEnamel'].update(confidence=.3),
                lambda f:f['mouth']['pairedEnamel'].update(bands={}),
                lambda f:f['mouth']['pairedEnamel']['bands']['maxilla'].update(yMm=[-50.,-60.]),
                lambda f:f['mouth']['pairedEnamel']['bands']['maxilla'].update(yMm=[-60.,-59.])]:
            fit=self.fit()
            mutate(fit.studies['stretch'])
            cases.append(fit)
        for f in cases:self.assertIsNone(support(f.studies,read_prior()['motion']))

    def test_width_and_lift_are_bounded_without_moving_the_measured_jaw(self):
        f=self.fit()
        original=deepcopy(f)
        original.studies['stretch']['mouth'].pop('pairedEnamel')
        prior=targets(original)
        calibrated=targets(f)
        self.assertEqual(set(f.studies),set(REAL))
        for k,r in calibrated.studies.items():
            if k in REAL:
                self.assertIs(r,f.studies[k])
                continue
            self.assertTrue(r['prior'])
            self.assertNotIn('source',r)
            a,b=r['mouth'],prior.studies[k]['mouth']
            if k not in ('gentle','full','laugh'):
                self.assertEqual(a,b)
                continue
            self.assertLess(a['aperture'],b['aperture'])
            self.assertLessEqual(a['width'],b['width'])
            if k=='full':self.assertLess(a['width'],b['width'])
            self.assertGreater(a['width'],f.studies['neutral']['mouth']['width'])
            self.assertAlmostEqual(a['left']+a['right'],b['left']+b['right'])
            q=np.asarray(a['lips'])
            self.assertTrue(np.all(np.diff(q,axis=0)<=1.e-10))
            np.testing.assert_allclose(q[1,[0,-1]],q[2,[0,-1]])
            np.testing.assert_allclose(q[2:,20],np.asarray(b['lips'])[2:,20])
            self.assertAlmostEqual(a['aperture'],q[1,20]-q[2,20])

    def test_broad_supported_and_measured_smiles_untouched(self):
        f=self.fit(outer=22.,inner=20.,lift=12.)
        baseline=deepcopy(f)
        baseline.studies['stretch']['mouth'].pop('pairedEnamel')
        old=targets(baseline)
        for key,row in targets(f).studies.items():
            if row.get('prior'):self.assertEqual(row['mouth'],old.studies[key]['mouth'])
        f.identity['captureMode']='full'
        f.studies['full']=deepcopy(f.studies['stretch'])
        self.assertIs(targets(f),f)
