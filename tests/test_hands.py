import json
import unittest

import cv2
import numpy as np

from mlpiano.hands import HandFeatures, HandTracker


PROFILE = {"passed": True, "slope": 0.0, "intercept_px": 8.0, "image_size": [200, 200]}


def hand(offset=(0, 0)):
    points = [(92, 157), (71, 138), (54, 131), (46, 121), (36, 109)]
    for x, tip_y in ((68, 60), (87, 51), (108, 61), (127, 78)):
        points.extend([(x, 115), (x, tip_y+34), (x, tip_y+14), (x, tip_y)])
    return np.float32(points) + np.float32(offset)


class HandTest(unittest.TestCase):
    def setUp(self):
        self.features = HandFeatures(PROFILE)
        self.z = np.full((200, 200), 610, np.uint16)
        self.features.set_reference(np.full_like(self.z, 650))
        self.skeleton = hand()

    def observe(self, t, z=None):
        return self.features.measure([(self.skeleton, "Right", 0.9)], self.z if z is None else z, t)

    def test_requires_measured_registration(self):
        with self.assertRaisesRegex(ValueError, "this setup"):
            HandFeatures()

    def test_current_setup_vertical_residual_is_applied_to_tip_and_mask(self):
        features = HandFeatures({**PROFILE, "dy_px": 6.0})
        hands, mask = features.measure([(self.skeleton, "Right", 0.95)], self.z, 0.0)
        for finger in hands[0]["fingers"]:
            x, y = finger["rgb_xy"]
            self.assertEqual(finger["depth_xy"], [x + 8, y + 6])
            self.assertTrue(mask[int(y) + 6, int(x) + 8])

    def test_registration_mask_five_fingers_and_json(self):
        hands, mask = self.observe(0)
        self.assertEqual([f["number"] for f in hands[0]["fingers"]], [1, 2, 3, 4, 5])
        self.assertEqual(hands[0]["landmarks_rgb"], self.skeleton.tolist())
        self.assertEqual(mask.dtype, bool)
        for f in hands[0]["fingers"]:
            x, y = f["rgb_xy"]
            self.assertEqual(f["depth_xy"], [x+8, y])
            self.assertTrue(mask[int(y), int(x)+8])
            self.assertEqual(f["depth_mm"], 610)
        self.assertFalse(mask[180,160])
        json.dumps(hands, allow_nan=False)

    def test_independent_finger_travel_relative_to_hand_common_motion(self):
        for t in (0.01, 0.04, 0.07):
            self.observe(t)
        z = self.z + 2
        middle = self.skeleton[12].astype(int) + (8, 0)
        cv2.line(z, tuple(middle), tuple(middle+(0, 14)), 621, 11)
        h = self.observe(0.10, z)[0][0]
        self.assertEqual(h["common_delta_mm"], 2.0)
        self.assertEqual(h["fingers"][2]["delta_mm"], 11.0)
        self.assertEqual(h["fingers"][2]["independent_delta_mm"], 9.0)
        self.assertEqual(h["fingers"][2]["relative_palm_delta_mm"], 9.0)
        for j in (0, 1, 3, 4):
            self.assertEqual(h["fingers"][j]["independent_delta_mm"], 0.0)

    def test_background_or_holes_and_crossed_tips_are_missing(self):
        z = np.full_like(self.z, 650)
        self.assertTrue(all(f["depth_mm"] is None for f in self.observe(0,z)[0][0]["fingers"]))
        self.assertTrue(all(f["valid_fraction"] == 0 for f in self.observe(.03,z*0)[0][0]["fingers"]))
        self.skeleton[12] = self.skeleton[8]
        self.skeleton[11] = self.skeleton[7]
        h, _ = self.observe(.20)
        self.assertIsNone(h[0]["fingers"][1]["depth_mm"])
        self.assertIsNone(h[0]["fingers"][2]["depth_mm"])

    def test_missing_frame_holds_mask_only_then_expires(self):
        hands, _ = self.observe(0)
        first = hands[0]["track_id"]
        hands, mask = self.features.measure([], self.z, .03)
        self.assertEqual(hands, [])
        self.assertTrue(mask.any())
        self.assertFalse(self.features.measure([], self.z, .14)[1].any())
        hand_now = self.observe(.18)[0][0]
        self.assertEqual(hand_now["track_id"], first)
        self.assertIsNone(hand_now["fingers"][0]["delta_mm"])
        self.assertNotEqual(self.observe(.50)[0][0]["track_id"], first)

    def test_real_mediapipe_on_blank_image_gives_no_skeleton_or_depth(self):
        with HandTracker(registration=PROFILE) as tracker:
            hands, mask = tracker.observe(np.zeros((200, 200, 3), np.uint8), self.z, 0)
        self.assertEqual(hands, [])
        self.assertFalse(mask.any())


if __name__ == "__main__":
    unittest.main()
