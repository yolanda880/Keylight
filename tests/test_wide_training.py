import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from mlpiano.wide_training import _check_original_group, _evaluate, _fit, per_key, wilson_low
from tests.test_forest import archive


class WideTrainingTest(unittest.TestCase):
    def test_a_repeating_octave_must_still_cover_the_physical_reference(self):
        def key(name, x):
            return SimpleNamespace(note=name, key_type="white", rgb_polygon=[[x,0],[x+9,0],[x+9,30],[x,30]])
        old = [vars(key("C4", 50))]
        _check_original_group(old, [key("C4", 51), key("D4", 61)])
        with self.assertRaisesRegex(ValueError, "original key"):
            _check_original_group(old, [key("C4", 120), key("D4", 130)])

    def test_missing_pitch_and_wrong_key_stay_visible(self):
        down = {
            "D4": {"matched": 1, "offsets_ms": [32.], "extra_timestamps_s": [], "missed_timestamps_s": []},
            "A3": {"matched": 0, "offsets_ms": [], "extra_timestamps_s": [5.1], "missed_timestamps_s": []},
        }
        scores = {kind: {"per_key": down} for kind in ("KEY_DOWN", "KEY_UP")}
        result = per_key({"takes": [{"scores": scores}]}, ["C4", "D4", "A3"])
        self.assertEqual(result["A3"]["KEY_DOWN"]["extra"], 1)
        self.assertEqual(result["C4"]["pressed_key_status"], "no_positive_reference")
        self.assertIsNone(result["C4"]["KEY_DOWN"]["recall"])
        self.assertEqual(result["D4"]["pressed_key_status"], "observed_goal_on_sample")
        self.assertLess(result["D4"]["KEY_DOWN"]["recall_wilson_low"], .3)
        self.assertGreater(wilson_low(100, 100), .95)

    def test_fit_validation_and_locked_test(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for role in ("train", "validation", "test"):
                archive(root / role, role)
                manifest = root / role / "manifest.json"
                fields = json.loads(manifest.read_text())
                fields["geometry_scope"] = "visible_white_keys"
                manifest.write_text(json.dumps(fields))
            output = root / "fit"
            fitted = _fit([root / "train"], output)
            self.assertIsNone(fitted["selected"])
            self.assertGreater(fitted["training_coverage"]["C4"]["observable_down"], 0)
            with self.assertRaisesRegex(ValueError, "Validation must precede"):
                _evaluate([root / "test"], output, "test")
            with self.assertRaisesRegex(ValueError, "Duplicate original"):
                _evaluate([root / "train"], output, "validation")
            valid = _evaluate([root / "validation"], output, "validation")
            self.assertEqual(set(valid["validation"]), {"fast_rule", "B_surface"})
            test = _evaluate([root / "test"], output, "test")
            self.assertEqual(list(test["test"]), [valid["selected"]])
            self.assertEqual(test["test"][valid["selected"]]["per_key"]["D4"]["KEY_DOWN"]["reference_count"], 1)
            with self.assertRaisesRegex(ValueError, "single held-out"):
                _evaluate([root / "test"], output, "test")
