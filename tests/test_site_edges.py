from pathlib import Path
import unittest

import numpy as np

from mlpiano.site import calibrate_layout


class KeyboardEdgeTests(unittest.TestCase):
    def test_shadow_does_not_shift_selected_five_keys_by_an_octave(self):
        fixture = Path(__file__).with_name("fixtures") / "reconnect_white_edges.npz"
        with np.load(fixture, allow_pickle=False) as data:
            rgb, depth = data["bgr_0"], data["depth_0"]
        baseline = calibrate_layout(rgb, depth)
        # Side illumination splits the bright component near the center.
        # The key positions and the measured depth pattern are unchanged.
        column = np.arange(rgb.shape[1])
        exposure = 1.0 - .35 * np.clip((column - 245) / 130, 0, 1)
        darker = (rgb * exposure[None,:,None]).astype(np.uint8)
        current = calibrate_layout(darker, depth)
        np.testing.assert_allclose(current["corners"], baseline["corners"], atol=2)
        self.assertLessEqual(current["registration"]["heldout_x_max_px"], 3.5)
        self.assertLessEqual(current["registration"]["heldout_y_max_px"], 4)

    def test_reconnect_uses_visible_physical_edges_under_exposure_and_translation(self):
        # First baseline exposure from each real Astra session, in order:
        # 20261125-152202-685089, 20261125-152327-887788, 20261125-152622-221403.
        # For privacy only rows 175:360 contain original observations. Outside
        # rows repeat the nearest permitted row. No original hand session appears.
        fixture=Path(__file__).with_name("fixtures")/"reconnect_white_edges.npz"
        ends=[]
        with np.load(fixture,allow_pickle=False) as f:
            for i in range(3):
                profile=calibrate_layout(f[f"bgr_{i}"],f[f"depth_{i}"])
                corners=np.array(profile["corners"])
                ends.append([np.mean(corners[:2,1]),np.mean(corners[2:,1])])
                self.assertEqual(profile["version"],2)
                for fit in profile["observed_boundary_fits"].values():
                    self.assertGreaterEqual(sum(fit["supported"]),3)
                    self.assertLess(fit["fit_max_error_px"],2.5)
        # Static front and back brightness transitions, independently checked
        # on archived images. Only the last recording is shifted upward.
        np.testing.assert_allclose(ends,[[210.5,337],[210.5,336.5],[197,323]],atol=1.6)
        heights=np.diff(np.array(ends),axis=1).ravel()
        self.assertLess(np.ptp(heights),2)


if __name__=="__main__":
    unittest.main()
