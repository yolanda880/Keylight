import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from mlpiano.acquisition import Camera, Frame, decode_note
from mlpiano.archive import SessionWriter, audit_session, read_midi, replay


class AcquisitionTests(unittest.TestCase):
    def test_zero_velocity_note_on_is_release_and_other_messages_are_ignored(self):
        self.assertEqual(decode_note(0x643C92), dict(kind="KEY_DOWN", channel=3, note=60, velocity=100))
        self.assertEqual(decode_note(0x003C92)["kind"], "KEY_UP")
        self.assertEqual(decode_note(0x013C82)["kind"], "KEY_UP")
        self.assertIsNone(decode_note(0x643CB2))

    def test_astra_reader_preserves_device_timing_and_uint16(self):
        camera = Camera(max_pair_ms=1000)
        camera.started = True
        rgb = np.zeros((480, 640, 3), np.uint8)
        camera.color = Mock()
        camera.color.retrieve.return_value = True, rgb
        camera.sdk = Mock()
        camera.stream = Mock()
        # Verify stride padding is correctly discarded without interpreting it as depth.
        padded = np.full((480, 642), 65535, dtype=np.uint16)
        padded[:, :640] = np.arange(640, dtype=np.uint16)
        native = SimpleNamespace(height=480, width=640, stride=1284, timestamp=234567,
                                 frameIndex=88, get_buffer_as_uint16=lambda: padded, close=Mock())
        camera.stream.read_frame.return_value = native
        camera.last_sequence = 84
        frame = camera.read()
        native.close.assert_called_once()
        np.testing.assert_array_equal(frame.depth_mm, padded[:, :640])
        padded[:] = 65535
        self.assertEqual(frame.depth_mm[19, 0], 0)
        self.assertEqual(frame.depth_mm[19, 638], 638)
        self.assertEqual(frame.metadata["depth_device_us"], 234567)
        self.assertEqual(frame.metadata["depth_index_gap"], 3)
        self.assertLessEqual(frame.metadata["host_start_s"], frame.timestamp_s)
        self.assertLessEqual(frame.timestamp_s, frame.metadata["host_end_s"])

    def test_archive_roundtrip_even_after_interrupted_session(self):
        rng = np.random.default_rng(555)
        depth = rng.integers(0, 65536, size=(29, 43), dtype=np.uint16)
        depth[1, 2], depth[2, 1] = 0, 65535
        bgr = rng.integers(0, 256, size=(*depth.shape, 3), dtype=np.uint8)
        mask = rng.random(depth.shape) < .3
        meta = {"depth_device_us": 777}
        midi = dict(timestamp_s=50.01, channel=1, note=64, kind="KEY_DOWN", velocity=80)
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "run"
            with self.assertRaisesRegex(RuntimeError, "hardware unplugged"):
                with SessionWriter(folder, {"source": "synthetic"}) as out:
                    out.append(Frame(bgr, depth, 50., meta), [], mask, {"D4": {"delta_mm": None}}, "rest")
                    out.add_midi(midi)
                    # A concurrent reader can already retrieve the committed frame.
                    self.assertEqual(len(list(replay(folder))), 1)
                    raise RuntimeError("hardware unplugged")
            samples = list(replay(folder))
            self.assertEqual(len(samples), 1)
            frame = samples[0]
            np.testing.assert_array_equal(frame.bgr, bgr)
            np.testing.assert_array_equal(frame.depth_mm, depth)
            np.testing.assert_array_equal(frame.analysis["hand_mask"], mask)
            self.assertEqual(frame.metadata, meta)
            self.assertIsNone(frame.analysis["features"]["D4"]["delta_mm"])
            self.assertEqual(frame.analysis["phase"], "rest")
            self.assertEqual(read_midi(folder), [midi])
            with self.assertRaises(FileExistsError):
                with SessionWriter(folder, {}):
                    pass

    def test_quality_audit_reports_sampling_and_unreliable_midi(self):
        rgb = np.zeros((4, 3, 3), np.uint8)
        depth = np.ones((4, 3), np.uint16)
        with tempfile.TemporaryDirectory() as root:
            with SessionWriter(root, {}) as out:
                for i in range(3):
                    frame = Frame(rgb, depth, 20+i*.04, {"depth_index_gap": [None, 2, 0][i],
                                  "depth_device_us": 100+40000*i, "host_read_duration_ms": 32.})
                    out.append(frame, [], depth>5, {}, "reference")
                self.assertFalse(audit_session(root)["midi"]["balanced_notes_in_capture"])
                edge = dict(channel=3, note=60, velocity=99)
                out.add_midi(dict(edge, kind="KEY_DOWN", timestamp_s=20.01, driver_ms=10))
                out.add_midi(dict(edge, kind="KEY_UP", timestamp_s=20.06, driver_ms=60))
                quality = audit_session(root)
                self.assertTrue(quality["midi"]["balanced_notes_in_capture"])
                self.assertAlmostEqual(quality["fps"], 25)
                self.assertEqual(quality["depth_frame_index_missing"], 2)
                self.assertAlmostEqual(quality["midi"]["nearest_frame_abs_ms"]["median"], 15.)
                out.add_midi(dict(kind="MIDI_ERROR", timestamp_s=20.05))
                out.add_midi(dict(edge, kind="KEY_DOWN", timestamp_s=21.05))
                broken = audit_session(root)["midi"]
                self.assertFalse(broken["balanced_notes_in_capture"])
                self.assertEqual(broken["outside_capture"], 1)
                self.assertEqual(broken["input_errors"], 1)


if __name__ == "__main__":
    unittest.main()
