import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mlpiano.acquisition import Frame
from mlpiano.archive import SessionWriter
from mlpiano.report import make_report


def fixture(folder, events, verified=True):
    key = {"note":"C4", "midi":60, "regions":{"front":[[2,2],[8,2],[8,8],[2,8]]}}
    rgb = np.zeros((12, 16, 3), np.uint8)
    manifest = {"keys":[key], "source":"synthetic", "session_id":"fixture", "pitch_verified":verified,
                "midi_anchor_channel":1}
    with SessionWriter(folder, manifest) as writer:
        for i in range(20):
            phase = "baseline" if i < 4 else "middle"
            # The cue covers many genuine negative frames as well as the press.
            down = 6 <= i <= 11
            delta = None if i == 14 else float(down)*8.
            depth = np.full(rgb.shape[:2], 500+8*int(down), np.uint16)
            f = Frame(rgb, depth, 30+i*.1)
            tip = {"track_id":7, "handedness":"Right", "fingers":[{"name":"middle","mapped_note":"C4",
                   "depth_mm": None if i == 14 else 475., "delta_mm":delta, "independent_delta_mm":delta}]}
            features = {"C4":{"delta_mm":delta, "noise_mm":1., "visible_fraction":.5 if delta is not None else 0.,
                        "occluded_fraction":.5, "valid_fraction":1., "reliable":delta is not None,
                        "front_visible_fraction":.7, "front_delta_mm":delta}}
            writer.append(f, [tip] if phase != "baseline" else [], np.zeros(depth.shape,bool), features, phase)
        for t, kind in events:
            writer.add_midi(dict(timestamp_s=t, channel=1, note=60, kind=kind, velocity=80))


class FeasibilityTests(unittest.TestCase):
    def test_contact_conditioning_coverage_and_real_plots_on_synthetic_archive(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            fixture(path/"session", [(30.6,"KEY_DOWN"), (31.2,"KEY_UP")])
            out = path/"plots"
            result = make_report(path/"session", out)
            self.assertTrue(result["contact_conditioned_comparison"])
            stats = result["scenarios"]["middle"]["keys"]["C4"]
            self.assertEqual(stats["contact_delta_mm"]["down_minus_up_median_mm"], 8.)
            self.assertEqual(stats["regions"]["front"]["measured_frames"], 15)
            self.assertEqual(stats["delta_available_fraction"], 15/16)
            finger = result["scenarios"]["middle"]["fingers"]["middle"]
            self.assertAlmostEqual(finger["frames_with_depth_fraction"], 15/16)
            for name in ["key-C4.png", "finger-thumb.png", "finger-middle.png"]:
                self.assertEqual((out/name).read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            with (out/"key_measurements.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["midi_contact"], "")
            self.assertEqual(rows[6]["midi_contact"], "boundary")
            self.assertEqual(rows[7]["midi_contact"], "down")

    def test_missing_midi_or_unverified_pitch_never_convert_cues_to_labels(self):
        with tempfile.TemporaryDirectory() as root, patch("mlpiano.report._plot_key"), patch("mlpiano.report._plot_fingers"):
            base = Path(root)
            for name, events, verified in [("missing",[],True), ("unverified",[(30.6,"KEY_DOWN"), (31.2,"KEY_UP")],False),
                                           ("incomplete",[(30.6,"KEY_DOWN")], True)]:
                path = base/name
                fixture(path,events,verified)
                report = make_report(path,path/"report")
                self.assertFalse(report["contact_conditioned_comparison"])
                self.assertNotIn("contact_delta_mm",report["scenarios"]["middle"]["keys"]["C4"])
                self.assertTrue(report["label_limitation"])


if __name__ == "__main__":
    unittest.main()
