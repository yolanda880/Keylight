import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from mlpiano import trial
from mlpiano.acquisition import Frame
from mlpiano.surfaces import calibrate_layout


class PlaybackCamera:
    def __init__(self, rgb, depth):
        self.rgb = rgb
        self.depth = depth
        self.index = 0

    def read(self):
        self.index += 1
        return Frame(self.rgb, self.depth, self.index / 30., {"depth_frame_index": self.index})


class RealignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(Path(__file__).with_name("fixtures") / "komplete_dark_empty.npz") as fixture:
            cls.rgb, cls.depth = fixture["bgr"], fixture["depth_mm"]
        cls.profile = calibrate_layout(cls.rgb,cls.depth)

    def test_positioning_waits_for_new_confirmation_and_snapshots_raw_depth(self):
        cam = PlaybackCamera(self.rgb, self.depth)
        with TemporaryDirectory() as directory, patch.object(trial, "LIVE", Path(directory)):
            base = Path(directory)
            (base/"align-ready.request").touch()
            (base/"alignment-snapshot.request").touch()
            def display(image):
                self.assertGreaterEqual(image.shape[1], 2*self.rgb.shape[1])
                if cam.index == 3:
                    (base/"align-ready.request").touch()
                return -1
            with patch.object(trial, "show", side_effect=display):
                trial.position_camera(cam)
            self.assertEqual(cam.index, 3)
            self.assertEqual(json.loads((base/"status.json").read_text())["state"], "positioning")
            with np.load(base/"alignment-frame.npz") as snap:
                np.testing.assert_array_equal(snap["depth_mm"], self.depth)
                np.testing.assert_array_equal(snap["bgr"], self.rgb)

    def test_moving_discards_octave_and_waits_for_unobstructed_valid_surfaces(self):
        cam = PlaybackCamera(self.rgb, self.depth)
        measured = []
        manifest = {"pitch_verified":True, "anchor_midi":60, "setup_profile":self.profile}
        tracker = MagicMock()
        opened = tracker.__enter__.return_value
        # First attempt is interrupted by a hand; later measurements are fully hands-off.
        opened.observe.side_effect = [([{"track_id":1}],None)] + [([],None)]*20
        def live(camera, hand_tracker, keys, baseline, dashboard, folder, profile, **kwargs):
            self.assertIs(camera,cam)
            self.assertTrue(np.any(np.isfinite(baseline.median_mm)))
            measured.append([k.note for k in keys if k.key_type=="white"])
            if len(measured) == 1:
                return "reposition"
            raise KeyboardInterrupt
        with TemporaryDirectory() as directory:
            base = Path(directory)
            with (patch.object(trial,"LIVE",base), patch.object(trial,"WHITE_SETTINGS",base/"edges.json"),
                  patch.object(trial,"BASE_FRAMES",3), patch.object(trial,"show",return_value=-1),
                  patch.object(trial,"HandTracker",return_value=tracker), patch.object(trial,"position_camera") as position,
                  patch.object(trial,"calibrate_layout",side_effect=[ValueError("piano moving")]+[self.profile]*5),
                  patch.object(trial,"live_view",side_effect=live), self.assertRaises(KeyboardInterrupt)):
                trial.monitor_camera(cam,base,manifest)
            position.assert_called_once_with(cam)
            self.assertEqual(measured, [["C4","D4","E4","F4","G4"],["W1","W2","W3","W4","W5"]])
            result=json.loads((base/"measured-alignment.json").read_text())
            self.assertFalse(result["pitch_verified"])
            self.assertEqual(result["baseline_frames"],3)
            self.assertEqual([k["note"] for k in result["keys"]],measured[1])
            self.assertFalse(json.loads((base/"pitch-anchor.json").read_text())["pitch_verified"])
            self.assertEqual(opened.set_reference.call_count,2)


if __name__ == "__main__":
    unittest.main()
