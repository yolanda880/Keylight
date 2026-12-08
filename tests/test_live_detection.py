from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from mlpiano.acquisition import Frame
from mlpiano.archive import BackgroundSessionWriter, read_midi, replay
from mlpiano.live import LiveDetection


def row(delta, ambiguous=False):
    return dict(reliable=True, visible_fraction=.9, delta_mm=delta, noise_mm=.25,
                middle_delta_mm=delta,middle_visible_fraction=.9,
                rear_delta_mm=delta,rear_visible_fraction=.9,
                ambiguous_finger_assignment=ambiguous)


class LiveTests(unittest.TestCase):
    def baseline(self, directory):
        cfg=Path(directory)/"mode.json"
        cfg.write_text('{"mode":"baseline"}')
        return LiveDetection([SimpleNamespace(note="E4",key_type="white")],cfg)

    def test_camera_confirmation_dispatch_and_persistent_finger_identity(self):
        with TemporaryDirectory() as tmp:
            detector=self.baseline(tmp)
            hands=[{"handedness":"Right","track_id":3,"fingers":[{"mapped_note":"E4","name":"middle"}]}]
            for stamp,amount in [(1.,0.),(1.04,0.),(1.08,6.)]:
                self.assertEqual(detector.update(stamp,hands,{"E4":row(amount)}),[])
            with patch("mlpiano.live.time.perf_counter_ns",return_value=1_151_000_000):
                down,=detector.update(1.12,hands,{"E4":row(6.)})
            self.assertEqual((down["event_type"],down["finger_candidate"]),("KEY_DOWN","Right middle"))
            self.assertEqual((down["timestamp_s"],down["dispatch_host_s"]),(1.12,1.151))
            detector.update(1.16,[],{"E4":row(0.)})
            up,=detector.update(1.2,[],{"E4":row(0.)})
            self.assertEqual((up["event_type"],up["finger_candidate"]),("KEY_UP","Right middle"))

    def test_overlapping_fingers_never_name_a_player_finger(self):
        with TemporaryDirectory() as tmp:
            detection=self.baseline(tmp)
            hands=[{"handedness":"Left","track_id":1,"fingers":[{"mapped_note":"E4","name":"index"}]}]
            detection.update(3.,hands,{"E4":row(7.,True)})
            evt,=detection.update(3.05,hands,{"E4":row(7.,True)})
            self.assertIsNone(evt["finger_candidate"])

    def test_background_archive_orders_all_frames_and_flushes_midi(self):
        rgb=np.zeros((6,8,3),np.uint8)
        mask=np.zeros((6,8),bool)
        with TemporaryDirectory() as directory:
            with BackgroundSessionWriter(directory,{},capacity=2) as writer:
                for i in range(9):
                    depth=np.full((6,8),i+1,np.uint16)
                    writer.append(Frame(rgb,depth,i+1.),[],mask,{},"quiet")
                writer.add_midi({"timestamp_s":5.5,"kind":"KEY_DOWN","note":64,"channel":1})
            self.assertEqual([int(f.depth_mm[0,0]) for f in replay(directory)],list(range(1,10)))
            self.assertEqual(read_midi(directory)[0]["timestamp_s"],5.5)

    def test_background_writer_failure_reaches_caller(self):
        with TemporaryDirectory() as directory, self.assertRaises(ValueError):
            with BackgroundSessionWriter(directory,{},capacity=1) as writer:
                for _ in range(4):
                    writer.append(Frame(np.zeros((2,2,3),np.uint8),np.zeros((2,2),np.float32),1.),
                                  [],np.zeros((2,2),bool),{},"invalid")
