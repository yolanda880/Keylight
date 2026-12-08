from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from mlpiano.fixed_pitch import fixed_reference
from mlpiano.site import calibrate_layout
from mlpiano.wide_layout import locate_visible_keys


def scene(seed, black_lanes, white_lanes):
    image = np.full((180, 700, 3), 225, np.uint8)
    for lane in black_lanes:
        x = int(seed - lane * 22)
        image[66:153, max(x - 7, 0):max(x + 7, 0)] = 24
    keys = [SimpleNamespace(lane=i, key_type="white") for i in white_lanes]
    evidence = {"keys": [dict(lane=i, partial=False, usable_regions=3) for i in white_lanes]}
    profile = dict(corners=[[seed, 20], [seed-110, 20], [seed-110, 153], [seed, 153]],
                   anchor_lane=1, anchor_pitch_class="C", visible_white_key_count=5,
                   measured_seams=[True]*6, black_pattern_agreement=1., registration={"passed": True})
    return profile, keys, evidence, image


class FixedPitchTest(unittest.TestCase):
    def test_recorded_keyboard_ranges_restore_independently_of_anchor_pixels(self):
        with np.load(Path(__file__).parent / "fixtures/reconnect_white_edges.npz") as fixture:
            rgb, depth = fixture["bgr_2"], fixture["depth_2"]
        profile = calibrate_layout(rgb, depth)
        keys, evidence = locate_visible_keys(rgb, depth, profile)
        self.assertEqual(fixed_reference(profile, keys, evidence, rgb)["anchor_midi"], 60)

    def test_same_white_span_disambiguated_by_complete_visible_black_groups(self):
        groups = [c + d for c in [-13, -6, 1, 8] for d in (0, 1, 3, 4, 5)]
        args = scene(345, groups, range(-12, 9))
        result = fixed_reference(*args)
        self.assertEqual(result["anchor_midi"], 60)
        self.assertEqual(result["observed_black_after_lanes"], groups)
        # Only an isolated dark key-shaped object beyond the certain octaves.
        incomplete = [i for i in groups if i < 8] + [13]
        self.assertIsNone(fixed_reference(*scene(345, incomplete, range(-12, 9))))

    def test_seed_can_be_another_C_on_the_same_physical_keyboard(self):
        groups = [c + d for c in [-20, -13, -6, 1] for d in (0, 1, 3, 4, 5)]
        result = fixed_reference(*scene(181, groups, range(-19, 7)))
        self.assertEqual(result["anchor_midi"], 72)

    def test_detached_partial_or_unregistered_evidence_cannot_choose_an_octave(self):
        profile, keys, evidence, rgb = scene(345, [], [-13, *range(1, 8), 14])
        self.assertIsNone(fixed_reference(profile, keys, evidence, rgb))
        profile, keys, evidence, rgb = scene(345, [], range(-12, 16))
        for row in evidence["keys"]:
            row["partial"] = row["lane"] < -4 or row["lane"] > 8
        self.assertIsNone(fixed_reference(profile, keys, evidence, rgb))
        profile["registration"]["passed"] = False
        self.assertIsNone(fixed_reference(profile, keys, evidence, rgb))

    def test_reconstructed_seams_do_not_count_as_independent_white_pitch_evidence(self):
        profile, keys, evidence, rgb = scene(345, [], range(-12, 15))
        for row in evidence["keys"]:
            if row["lane"] not in range(1, 6):
                row["boundary_source"] = "black_key_group"
        self.assertIsNone(fixed_reference(profile, keys, evidence, rgb))
