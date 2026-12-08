import json
from types import SimpleNamespace
import unittest

import numpy as np

from mlpiano.display import Dashboard
from mlpiano.fusion import associate


def key(name, x, shape="white"):
    p = np.float32([[x,6], [x+12,6], [x+12,45], [x,45]])
    return SimpleNamespace(note=name, rgb_polygon=p, depth_polygon=p,
                           regions={"front":p}, key_type=shape)


def finger(x, y=18):
    return dict(name="middle", rgb_xy=[x,y], depth_xy=[x,y],
                depth_mm=600, delta_mm=3, reliability=.9)


def hand_with(*positions):
    return {"fingers":[finger(x) for x in positions],"common_delta_mm":1.0}


class FusionTests(unittest.TestCase):
    def test_multiple_keys_and_lateral_seam_ambiguity(self):
        keys = [key("C4",0), key("D4",12), key("E4",24)]
        hands = [hand_with(6,18,24)]
        features = {k.note:{"delta_3frame_mm":4.0,"reliable":True} for k in keys}
        associate(keys,hands,features)
        f0,f1,f2 = hands[0]["fingers"]
        self.assertEqual(f0["mapped_note"], "C4")
        self.assertAlmostEqual(f0["key_uv"][0],.5)
        self.assertAlmostEqual(f0["key_uv"][1],12/39)
        self.assertEqual(f0["sample_region"], "front")
        self.assertEqual(features["C4"]["finger_key_cochange_mm"],3.0)
        self.assertEqual(f1["mapped_note"], "D4")
        self.assertEqual(features["D4"]["candidate_finger_count"],2)
        self.assertTrue(features["D4"]["ambiguous_finger_assignment"])
        self.assertIsNone(features["D4"]["finger_key_cochange_mm"])
        self.assertIsNone(f2["mapped_note"])
        self.assertEqual(f2["candidate_notes"], ["D4","E4"])
        json.dumps(features, allow_nan=False)

    def test_rear_contour_gap_and_fingers_outside_keys(self):
        c = key("C4",0)
        c.rgb_polygon = np.float32([[0,0],[15,0],[15,10],[8,10],[8,40],[3,40],[3,10],[0,10]])
        hands = [hand_with(5,12,40)]
        associate([c],hands, {})
        self.assertEqual([f["mapped_note"] for f in hands[0]["fingers"]],["C4",None,None])
        self.assertAlmostEqual(hands[0]["fingers"][0]["key_uv"][1], 18/40)

    def test_unreliable_or_missing_surfaces_never_imply_agreement(self):
        features = {"C4":{"reliable":False, "delta_3frame_mm":5.0}}
        hands = [hand_with(6)]
        associate([key("C4",0)],hands,features)
        self.assertIsNone(features["C4"]["finger_key_cochange_mm"])
        self.assertTrue(features["C4"]["finger_depth_available"])
        self.assertNotIn("pressed",features["C4"])

    def test_draw_without_hands_with_incomplete_data(self):
        f = SimpleNamespace(bgr=np.zeros((480,640,3),np.uint8),
                            depth_mm=np.zeros((480,640),np.uint16),timestamp_s=1.)
        ui = Dashboard()
        image = ui.draw(f,[key("C4", 150)],[],None,{},"Rest the hand","No MIDI labels", anchor="C4")
        self.assertEqual(image.shape,(704,1120,3))
        self.assertGreater(image.std(),0.)


if __name__ == "__main__":
    unittest.main()
