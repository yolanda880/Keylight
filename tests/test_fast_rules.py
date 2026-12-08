import unittest

from mlpiano.fast_rules import FastRuleDetector


def row(a=0., b=None, *, noise=.6, names=("middle","rear"), visibility=.85):
    b=a if b is None else b
    out=dict(reliable=True,delta_mm=(a+b)/2,noise_mm=noise,visible_fraction=visibility)
    for name,value in zip(names,(a,b)):
        out[name+"_visible_fraction"]=visibility
        out[name+"_delta_mm"]=value
        out[name+"_q25_mm"]=value-.25
        out[name+"_q75_mm"]=value+.25
    return out


class FastRuleTests(unittest.TestCase):
    def test_fast_same_key_repeats_and_chord_are_event_time_confirmed(self):
        detector=FastRuleDetector(["C","D"])
        events=[]
        for i,(c,d) in enumerate([(0,0),(6,7),(0,7),(6,0),(0,0)]):
            events.extend(detector.update(i*.04,{"C":row(c),"D":row(d)}))
        self.assertEqual([(e.key_id,e.event_type,round(e.timestamp_s,2)) for e in events],[
            ("C","KEY_DOWN",.04),("D","KEY_DOWN",.04),("C","KEY_UP",.08),
            ("C","KEY_DOWN",.12),("D","KEY_UP",.12),("C","KEY_UP",.16)])
        self.assertTrue(all(e.first_evidence_s==e.timestamp_s for e in events))

    def test_resting_and_comoving_fingers_do_not_vote_for_a_key(self):
        detector=FastRuleDetector(["C","D"])
        events=[]
        for i,(c,d) in enumerate([(0,0),(.5,1),(6,.5),(7,1.5),(0,1),(0,0)]):
            f=dict(finger_delta_mm=12, finger_common_motion_mm=10, candidate_finger_count=3)
            events.extend(detector.update(i*.05,{"C":dict(row(c),**f),"D":dict(row(d),**f)}))
        self.assertEqual([(e.key_id,e.event_type) for e in events],[("C","KEY_DOWN"),("C","KEY_UP")])

    def test_single_corrupted_strip_and_noise_do_not_fast_confirm(self):
        detector=FastRuleDetector(["C"])
        self.assertEqual(detector.update(0,{"C":row(0,0)}),[])
        self.assertEqual(detector.update(.05,{"C":row(11,0)}),[])
        self.assertEqual(detector.update(.10,{"C":row(0)}),[])
        self.assertEqual(detector.update(.15,{"C":row(4,noise=2.5)}),[])
        self.assertEqual(detector.update(.20,{"C":row(0)}),[])

    def test_new_visible_patches_require_a_second_observation(self):
        detector=FastRuleDetector(["D"])
        detector.update(0,{"D":row(0,names=("front_left","front_right"))})
        self.assertEqual(detector.update(.05,{"D":row(7)}),[])
        confirmed=detector.update(.10,{"D":row(7)})
        self.assertEqual((confirmed[0].timestamp_s,confirmed[0].first_evidence_s),(.10,.05))

    def test_complete_occlusion_cancels_without_fabricating_key_up(self):
        detector=FastRuleDetector(["D"])
        detector.update(0,{"D":row(0)})
        self.assertEqual(detector.update(.05,{"D":row(7)})[0].event_type,"KEY_DOWN")
        self.assertEqual(detector.update(.10,{}),[])
        self.assertEqual(detector.machines["D"].state,"UNKNOWN")
        self.assertEqual(detector.update(.41,{})[0].event_type,"CANCEL")
        self.assertEqual(detector.update(.46,{"D":row(7)}),[])
        self.assertEqual(detector.update(.51,{"D":row(0)}),[])
        self.assertEqual(detector.update(.56,{"D":row(0)}),[])
        self.assertEqual(detector.update(.61,{"D":row(7)})[0].event_type,"KEY_DOWN")

    def test_old_rest_cannot_authorize_fast_press_after_a_capture_gap(self):
        detector=FastRuleDetector(["D"])
        detector.update(0,{"D":row(0)})
        self.assertEqual(detector.update(.20,{"D":row(6)}),[])
        confirmed=detector.update(.25,{"D":row(7)})
        self.assertEqual(confirmed[0].first_evidence_s,.20)
        self.assertEqual(confirmed[0].timestamp_s,.25)
