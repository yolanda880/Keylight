import unittest
from pathlib import Path

import cv2
import numpy as np

from mlpiano.fixed_pitch import fixed_reference
from mlpiano.site import calibrate_layout
from mlpiano.wide_layout import _seam_tracks, locate_visible_keys


class WideLayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(Path(__file__).with_name("fixtures") / "reconnect_white_edges.npz") as frame:
            cls.bgr, cls.depth = frame["bgr_2"], frame["depth_2"]
        cls.profile = calibrate_layout(cls.bgr, cls.depth)

    def test_extends_seed_in_both_directions_preserving_actual_pitch(self):
        keys, evidence = locate_visible_keys(self.bgr, self.depth, self.profile, 60)
        self.assertEqual(evidence["accepted_count"], 28)
        self.assertEqual([k.lane for k in keys], list(range(-12, 16)))
        self.assertEqual([k.note for k in keys if 1 <= k.lane <= 5], ["C4","D4","E4","F4","G4"])
        self.assertEqual([k.note for k in (keys[0],keys[-1])], ["D2","C6"])
        for key in keys:
            self.assertGreaterEqual(len(key.regions), 2)
            for poly in (*key.regions.values(),key.rgb_polygon,key.depth_polygon):
                self.assertTrue(np.all((poly >= 0) & (poly <= [639,479])))

    def test_without_an_octave_reference_preserves_relative_lane_ids(self):
        keys, _ = locate_visible_keys(self.bgr, self.depth, self.profile)
        self.assertTrue(all(k.midi is None and k.note == f"W{k.lane}" for k in keys))
        with self.assertRaises(ValueError):
            locate_visible_keys(self.bgr, self.depth, self.profile, 62)

    def test_missing_surface_evidence_does_not_renumber_its_neighbors(self):
        keys, _ = locate_visible_keys(self.bgr, self.depth, self.profile)
        lane = next(k for k in keys if k.lane == 7)
        blocked = self.depth.copy()
        for patch in lane.regions.values():
            cv2.fillPoly(blocked, [np.rint(patch).astype(np.int32)], 0)
        remaining,evidence = locate_visible_keys(self.bgr, blocked, self.profile, 60)
        self.assertEqual([k.lane for k in remaining], [k.lane for k in keys if k.lane != 7])
        self.assertTrue(any(o["lane"] == 7 and "depth" in o["reason"] for o in evidence["omitted"]))
        self.assertEqual(next(k for k in remaining if k.lane == 8).note, "C5")

    def test_no_keyboard_texture_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "seams"):
            locate_visible_keys(np.full_like(self.bgr, 90), self.depth, self.profile)

    def test_recorded_casing_ends_white_key_run_and_restores_fixed_reference(self):
        # Real Astra Pro resting RGB-D at the position where W16 was the case.
        with np.load(Path(__file__).parent / "fixtures/a49_casing_20261201.npz") as frame:
            rgb, depth = frame["bgr"], frame["depth_mm"]
        profile = calibrate_layout(rgb, depth)
        keys, evidence = locate_visible_keys(rgb, depth, profile)
        self.assertEqual([k.lane for k in keys], list(range(-13, 16)))
        outside = {o["lane"] for o in evidence["omitted"]
                   if "casing" in o["reason"] and "rgb_polygon" not in o}
        self.assertEqual(outside, {-14, 16, 17})
        self.assertEqual(fixed_reference(profile, keys, evidence, rgb)["anchor_midi"], 60)

        # Reindex the same physical geometry from the next lower C. W16 is
        # now a real interior white key and both ends must still land in place.
        seams = _seam_tracks(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY), profile)
        a, b = seams[-7][0], seams[-2][0]
        shifted = dict(profile, corners=[a[0], b[0], b[1], a[1]])
        other_keys, _ = locate_visible_keys(rgb, depth, shifted)
        self.assertEqual([k.lane for k in other_keys], list(range(-6, 23)))
        self.assertEqual(other_keys[-1].note, "W22")
        np.testing.assert_allclose(other_keys[-1].rgb_polygon, keys[-1].rgb_polygon, atol=1)

    def test_washed_out_high_fronts_match_recorded_clear_seams_and_require_depth(self):
        clear, _ = locate_visible_keys(self.bgr, self.depth, self.profile, 72)
        truth = {k.note: k for k in clear}
        front, rear = self.profile["corners"][0][1], self.profile["corners"][3][1]
        glare = self.bgr.copy()
        glare[int(front-12):int(front+.35*(rear-front)), :150] = 254
        keys, evidence = locate_visible_keys(glare, self.depth, self.profile, 72)
        by_name = {k.note: k for k in keys}
        metrics = {row['note']: row for row in evidence['keys']}
        for note in ("F6", "G6", "A6", "B6"):
            self.assertEqual(metrics[note]["boundary_source"], "black_key_group")
            self.assertGreaterEqual(metrics[note]["usable_regions"], 2)
            np.testing.assert_allclose(by_name[note].rgb_polygon[:2], truth[note].rgb_polygon[:2], atol=2)
        self.assertEqual(metrics['C5']['boundary_source'], 'white_seams')
        np.testing.assert_allclose(by_name['C5'].rgb_polygon[:2], truth['C5'].rgb_polygon[:2], atol=.25)

        depth_hole = self.depth.copy()
        for patch in by_name['B6'].regions.values():
            cv2.fillPoly(depth_hole, [np.rint(patch).astype(np.int32)], 0)
        surviving, evidence = locate_visible_keys(glare, depth_hole, self.profile, 72)
        self.assertEqual([k.note for k in surviving], [k.note for k in keys if k.note != 'B6'])
        missing = next(o for o in evidence['omitted'] if o['lane'] == 14)
        self.assertIn('depth', missing['reason'])
        np.testing.assert_array_equal(missing['rgb_polygon'], by_name['B6'].rgb_polygon)
        np.testing.assert_array_equal(missing['depth_polygon'], by_name['B6'].depth_polygon)

        glare[int(front+.35*(rear-front)):int(rear), 25:94] = 254
        unsupported, _ = locate_visible_keys(glare, self.depth, self.profile, 72)
        self.assertTrue({'F6', 'G6', 'A6', 'B6'}.isdisjoint(k.note for k in unsupported))
