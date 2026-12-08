import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from mlpiano.live_anchor import measure_pitch, restore_pitch
from mlpiano.surfaces import calibrate_layout


class LiveAnchorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(Path(__file__).parent / "fixtures/komplete_dark_empty.npz") as data:
            cls.profile = calibrate_layout(data["bgr"], data["depth_mm"])

    def test_new_pose_and_explicit_invalidation_do_not_restore_old_session(self):
        original = dict(setup_profile=self.profile, pitch_verified=True, anchor_midi=60)
        moved = dict(self.profile, corners=(np.array(self.profile["corners"])+[30, 0]).tolist())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"pitch.json"
            self.assertEqual(restore_pitch(self.profile, path, original), 60)
            self.assertIsNone(restore_pitch(moved, path, original))
            path.write_text(json.dumps(dict(pitch_verified=False)))
            self.assertIsNone(restore_pitch(self.profile, path, original))

    def test_missing_device_does_not_interrupt_camera(self):
        camera = Mock()
        with patch("mlpiano.live_anchor.list_inputs", return_value=[]):
            self.assertIsNone(measure_pitch(camera, None, [], None, {}, "unused"))
        camera.read.assert_not_called()

    def run_anchor(self, path, displacement):
        camera = Mock()
        camera.read.side_effect = [SimpleNamespace(timestamp_s=t) for t in (1., 1.1, 1.2)]
        key = SimpleNamespace(key_type="white", note="W1", lane=1)
        midi = MagicMock()
        midi.__enter__.return_value = midi
        midi.name = "Study keyboard"
        midi.drain.side_effect = [
            [dict(kind="KEY_DOWN", channel=2, note=48)], [],
            [dict(kind="KEY_UP", channel=2, note=48)],
        ]
        resting = [dict(fingers=[dict(mapped_note="W1")])]
        evidence = [(resting, None, {"W1":dict(reliable=True, delta_mm=v, noise_mm=.4)})
                    for v in (0., displacement, 0.)]
        keys_pressed = [255, 255, ord("b") if displacement == 0. else 255]
        with (patch("mlpiano.live_anchor.list_inputs", return_value=[(0, midi.name)]),
              patch("mlpiano.live_anchor.MidiInput", return_value=midi),
              patch("mlpiano.live_anchor.Dashboard"), patch("mlpiano.trial.requested", return_value=False),
              patch("mlpiano.trial.observe", side_effect=evidence),
              patch("mlpiano.trial.publish"), patch("mlpiano.trial.show", side_effect=keys_pressed)):
            result = measure_pitch(camera, Mock(), [key], Mock(), self.profile, path)
        midi.__exit__.assert_called_once()
        return result

    def test_midi_and_resting_finger_without_surface_motion_cannot_label_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"pitch.json"
            self.assertIsNone(self.run_anchor(path, 0.))
            self.assertFalse(path.exists())

    def test_visible_stroke_and_balanced_midi_persist_actual_octave(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"pitch.json"
            self.assertEqual(self.run_anchor(path, 6.), 48)
            self.assertEqual(restore_pitch(self.profile, path), 48)
            self.assertEqual(json.loads(path.read_text())["midi_anchor_channel"], 2)
