import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mlpiano.wide_candidate import ContextCandidate, diagnostic


def surface(front, middle, rear, *, finger=False):
    values = dict(front_left=front,front_right=front,inner_left=front,inner_right=front,middle=middle,rear=rear)
    row = dict(reliable=True,visible_fraction=.8,noise_mm=.25,mapped_finger_count=int(finger),
               delta_mm=(middle+rear)/2 if front is None else front)
    for region,value in values.items():
        row[region+"_visible_fraction"] = .8 if value is not None else 0.
        for suffix in ("_q25_mm","_q75_mm","_delta_mm"):
            row[region+suffix] = value
    return row


class ContextTest(unittest.TestCase):
    def setUp(self):
        self.detector = ContextCandidate({"D2":38,"E2":40})
        for t in (0.,.035,.07):
            self.detector.update(t, {"D2":surface(0,0,0),"E2":surface(0,0,0)})

    def test_small_rear_witness_still_required_for_hidden_front(self):
        weak = surface(None,4.,.5)
        self.assertFalse(self.detector.update(.100,{"E2":weak}))
        events = self.detector.update(.135,{"E2":surface(None,4.,2.5)})
        self.assertEqual([(e.key_id,e.event_type) for e in events],[("E2","KEY_DOWN")])

    def test_sustained_adjacent_chord_can_confirm_without_second_visible_finger(self):
        first = surface(8.,5.,3.,finger=True)
        adjacent = surface(5.,2.,2.)
        def frame(stamp):
            return [e.key_id for e in self.detector.update(stamp,{"D2":first,"E2":adjacent}) if e.event_type=="KEY_DOWN"]
        self.assertEqual(frame(.10),["D2"])
        self.assertFalse(frame(.14))
        later = frame(.20) + frame(.235)
        self.assertEqual(later,["E2"])

    def test_an_identifiable_adjacent_finger_can_trigger_immediately(self):
        events = self.detector.update(.10,{"D2":surface(8.,5.,3.,finger=True),
                                           "E2":surface(5.,2.,2.,finger=True)})
        self.assertEqual(set(e.key_id for e in events),{"D2","E2"})

    def test_development_entry_rejects_test_split_before_opening_frames(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path/"manifest.json").write_text(json.dumps({"split":"test"}))
            with self.assertRaisesRegex(ValueError,"Development-only"):
                diagnostic(path)
