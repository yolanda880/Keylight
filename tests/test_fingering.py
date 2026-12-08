from types import SimpleNamespace
import unittest

from mlpiano.fingering import FingerAttribution


def key(note,x):
    return SimpleNamespace(note=note,key_type="white",rgb_polygon=[[x,10],[x+20,10],[x+20,90],[x,90]])


def hand(track=1,side="Right",confidence=.95,**points):
    return dict(track_id=track,handedness=side,handedness_score=confidence,
                fingers=[dict(name=n,rgb_xy=xy) for n,xy in points.items()])


class FingerTests(unittest.TestCase):
    def test_near_seam_and_endpoint_use_causal_history(self):
        t=FingerAttribution([key("C",10),key("D",31)])
        for i,(x,y) in enumerate([(10,10.2),(10.4,10.5),(9.3,10.7)]):
            t.update(.04*i,[hand(index=(x,y),middle=(42,40))],{})
        self.assertEqual(t.assign_downs(["C","D"]),{"C":"Right index","D":"Right middle"})

    def test_tied_contacts_and_uncertain_or_overlapping_hands_abstain(self):
        for hands in ([hand(index=(19,30),middle=(22,50))],
                      [hand(index=(20,40)),hand(2,"Left",index=(19,40))],
                      [hand(confidence=.42,index=(20,40))]):
            t=FingerAttribution([key("C",10)])
            for stamp in (0.,.04,.08):
                t.update(stamp,hands,{})
            self.assertIsNone(t.assign_downs(["C"])["C"])

    def test_same_finger_on_two_keys_cannot_receive_a_chord(self):
        t=FingerAttribution([key("C",10),key("D",30)])
        for stamp in (0.,.04,.08):
            t.update(stamp,[hand(thumb=(30,40))],{})
        self.assertEqual(t.assign_downs(["C","D"]),{"C":None,"D":None})
        self.assertIn("Same digit",t.reasons["C"])

    def test_uncertain_held_key_cannot_reassign_known_finger_before_release(self):
        t=FingerAttribution([key("C",10),key("D",31)])
        for stamp in (0.,.04,.08):
            t.update(stamp,[hand(index=(20,40))],{})
        self.assertEqual(t.assign_downs(["C"])["C"],"Right index")
        for stamp in (.12,.16,.20):
            t.update(stamp,[hand(index=(41,40))],{})
        self.assertIsNone(t.assign_downs(["D"])["D"])
        t.release("D")
        t.release("C")
        self.assertEqual(t.assign_downs(["D"])["D"],"Right index")

    def test_persistent_outside_another_key_and_dropped_hand(self):
        t=FingerAttribution([key("C",10)])
        for stamp in (0.,.04,.08):
            t.update(stamp,[hand(index=(5,40))],{})
        self.assertIsNone(t.assign_downs(["C"])["C"])
        t.update(.2,[hand(index=(19,40))],{})
        self.assertIsNone(t.assign_downs(["C"])["C"])
        t.update(.24,[],{})
        self.assertIsNone(t.assign_downs(["C"])["C"])
