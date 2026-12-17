"""An older rig can lack derived inner-cheek controls, but no public input can change."""
import copy,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ('scripts','pipeline')]
from compare_rebuild import paired_mouth,study_crop,transmission


class Comparison(unittest.TestCase):
    def setUp(self):
        ctrl={'jawOpen':1,'__jawArc':0}
        self.base=dict(subject='one',mode='Beauty',lighting='Capture',width=1000,height=620,
                       camera=dict(heightMm=67.58,pupilSpanMm=62.5),
                       poses={'opening':dict(controls=ctrl,source='transition',frames=[dict(yaw=90)])})
        self.recent=copy.deepcopy(self.base)
        self.controls=self.recent['poses']['opening']['controls']
        self.controls.update(__lining_hinge=1,__liningArc_hinge=0)

    def test_only_new_channel_pair_from_rig_is_allowed(self):
        paired_mouth((self.base,self.recent))
        self.assertEqual(len(self.base['poses']['opening']['controls']),2)
        for k,value in [('__jawArc',.1),('__liningArc_hinge',.1),('__surprise',.1),
                        ('jawOpen',.8),('jawForward',0),('__lining_hinge',.9)]:
            moved=copy.deepcopy(self.recent)
            moved['poses']['opening']['controls'][k]=value
            with self.subTest(key=k),self.assertRaises(ValueError):
                paired_mouth((self.base,moved))
        self.controls.pop('__lining_hinge')
        with self.assertRaises(ValueError):paired_mouth((self.base,self.recent))

    def test_camera_angle_and_evidence_match(self):
        for k,v in [('camera',{}),('lighting','Side'),('mode','Clay')]:
            with self.assertRaises(ValueError):paired_mouth((self.base,{**self.base,k:v}))
        for k,v in [('frames',[dict(yaw=-90)]),('source','capture')]:
            moved=copy.deepcopy(self.base)
            moved['poses']['opening'][k]=v
            with self.assertRaises(ValueError):paired_mouth((self.base,moved))
        self.base['poses']['opening']['frames'].append(dict(yaw=90))
        with self.assertRaises(ValueError):paired_mouth((self.base,self.base))

    def test_compare_sides_only_in_matched_portrait_samples(self):
        a={'transmission':.12412,'pixels':340}
        b={'transmission':.00281,'pixels':301}
        first=dict(portrait=a,left=a,right=b,interior=b)
        next_=dict(portrait=b,left=b,right=None,interior=a)
        self.assertEqual(transmission([first,next_]),dict(
            transmission=[12.412,.281],region='portrait',sides={'left':[12.412,.281]}))
        del next_['portrait']
        self.assertEqual(transmission([first,next_]),dict(
            transmission=[.281,12.412],region='interior',sides={}))
        with self.assertRaises(ValueError):
            transmission([first,dict(interior=dict(pixels=2,transmission=1.5))])

    def test_estimates_and_transitions_never_supply_a_crop(self):
        for source in ('prior','transition'):
            for yaw in (-90,0,47,90):
                self.base['poses']['opening']['source']=source
                self.assertIsNone(study_crop(None,'opening',yaw,self.base))
        self.base['poses']['opening']['source']='capture'
        for yaw in (-47,-90,75,-75):
            self.assertIsNone(study_crop(None,'opening',yaw,self.base))


if __name__=='__main__':unittest.main()
