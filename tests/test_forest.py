import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mlpiano.acquisition import Frame
from mlpiano.archive import SessionWriter
from mlpiano.forest import ForestDetector, VARIANTS, _columns, fit, test_frozen as evaluate_frozen, train_experiment
from mlpiano.forest_data import load_take, split_takes
from mlpiano.rules import DEFAULT_CONFIG


def key_features(down):
    delta = 6. if down else 0.
    return dict(delta_mm=delta, middle_delta_mm=delta, rear_delta_mm=delta,
                middle_visible_fraction=.9, rear_visible_fraction=.8,
                finger_delta_mm=delta, finger_relative_palm_mm=delta,
                finger_independent_delta_mm=delta, finger_reliability=.9, finger_depth_available=True,
                ambiguous_finger_assignment=False, reliable=True, visible_fraction=.9,
                usable_regions=2, noise_mm=.5)


def archive(folder, split, *, group=None, anchored=True, channel=1, complete=True):
    whites = {"C4":60,"D4":62}
    manifest = dict(session_id=folder.name, source_session_id=group or folder.name,
                    source="synthetic", split=split, pitch_verified=anchored, midi_anchor_channel=1,
                    keys=[dict(note=k,midi=v,key_type="white") for k,v in whites.items()])
    raw = np.full((4,4),500,np.uint16)
    bgr = np.zeros((*raw.shape,3),np.uint8)
    mask = np.zeros(raw.shape,bool)
    with SessionWriter(folder,manifest) as session:
        for i in range(100):
            down = 30 <= i < 60
            features = {k:key_features(down) for k in whites}
            session.append(Frame(bgr,raw,5+i*.05),[],mask,features,"rest" if i<20 else "free")
        for pitch in whites.values():
            for i, kind in ((30,"KEY_DOWN"),(60,"KEY_UP")):
                session.add_midi(dict(timestamp_s=5+i*.05,channel=channel,note=pitch,kind=kind))
    (folder/"summary.json").write_text(json.dumps({"completed":complete}))


class ForestTests(unittest.TestCase):
    def test_split_guards_and_quality(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive(root/"orig","train",group="raw")
            archive(root/"derivative","validation",group="raw")
            with self.assertRaisesRegex(ValueError,"Duplicate original"):
                split_takes({"train":[root/"orig"],"validation":[root/"derivative"]})
            with self.assertRaisesRegex(ValueError,"reserved for validation"):
                load_take(root/"derivative","train")
            for name,options in [("pitch",{"anchored":False}),("wrong_channel",{"channel":3}),
                                 ("incomplete",{"complete":False})]:
                archive(root/name,"train",**options)
                with self.assertRaises(ValueError):
                    load_take(root/name,"train")

    def test_ambiguous_silent_and_outside_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"train"
            archive(folder,"train")
            take = load_take(folder,"train")
            cfg = json.loads(DEFAULT_CONFIG.read_text())
            for variant in VARIANTS:
                model, stats = fit([take],variant,cfg)
                self.assertGreater(stats["up"], stats["down"])
                self.assertGreater(stats["skipped"]["edge_guard_or_no_label"],0)
                detector = ForestDetector(model, ["C4","D4"])
                self.assertIsNone(detector.update(.05,{}) or detector.probabilities["C4"])
                for i in range(1,5):
                    detector.update(i*.05+.05,{k:key_features(False) for k in detector.machines})
                down = key_features(True)
                down.update(midi_contact=False,phase="rest",pitch="X",timestamp_s=-12345,raw_rgb_x=999)
                events = detector.update(.30,{"C4":down, "D4":key_features(True)})
                self.assertEqual(detector.probabilities["C4"],detector.probabilities["D4"])
                events += detector.update(.35,{"C4":down, "D4":down})
                self.assertEqual([(e.key_id,e.event_type) for e in events],[("C4","KEY_DOWN"),("D4","KEY_DOWN")])
                self.assertTrue(all(not {"midi","stamp","phase","pitch"}.intersection(n.split("_"))
                                    for n in _columns(variant)))
                events = detector.update(.75,{})
                self.assertEqual([e.event_type for e in events],["CANCEL","CANCEL"])
                self.assertTrue(all(v is None for v in detector.probabilities.values()))

    def test_separate_train_validate_then_independent_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for role in ("train","validation","test"):
                archive(root/role,role)
            report=train_experiment([root/"train"],[root/"validation"],[],root/"fit")
            self.assertEqual(report["status"],"validation_only")
            self.assertEqual(set(report["validation"]),{"rule","fast_rule",*VARIANTS})
            self.assertIsNone(report["independent_test"])
            report=evaluate_frozen(root/"fit",[root/"test"])
            self.assertIn(report["selected"],{"rule","fast_rule",*VARIANTS})
            self.assertEqual(report["independent_test"]["combined"]["KEY_DOWN"]["matched"],2)
            self.assertEqual(report["independent_test"]["takes"][0]["by_task"]["free"]["KEY_UP"]["matched"],2)
            with self.assertRaisesRegex(ValueError,"already recorded"):
                evaluate_frozen(root/"fit",[root/"test"])

    def test_no_test_selection_from_development_only_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            archive(root/"train",None)
            report=train_experiment([root/"train"],[],[],root/"fit")
            self.assertEqual(report["status"],"training_only_no_holdout")
            self.assertIsNone(report["selected"])
            with self.assertRaisesRegex(ValueError,"Freeze a validation winner"):
                evaluate_frozen(root/"fit",[root/"train"])
            with self.assertRaisesRegex(ValueError,"only fit"):
                load_take(root/"train","validation")
