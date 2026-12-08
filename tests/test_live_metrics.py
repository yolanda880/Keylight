import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mlpiano.acquisition import Frame
from mlpiano.archive import SessionWriter
from mlpiano.live_metrics import evaluate_live


def write_take(path, *, with_midi=True):
    manifest=dict(session_id="synthetic_live_clock",source="synthetic",split="train",pitch_verified=True,
                  midi_anchor_channel=1,live_detector_mode="fast_rule",
                  keys=[dict(note="C4",midi=60,key_type="white"),dict(note="D4",midi=62,key_type="white")])
    rgb=np.zeros((2,3,3),np.uint8)
    z=np.ones((2,3),np.uint16)
    with SessionWriter(path,manifest) as writer:
        for i in range(21):
            stamp=round(10+i*.05,3)
            phase="rest" if i<4 else "scale" if i<14 else "clear"
            writer.append(Frame(rgb,z,stamp,dict(depth_frame_index=2*i)),[],z>2,{},phase)
        if with_midi:
            for kind,stamp in [("KEY_DOWN",10.19),("KEY_UP",10.47)]:
                writer.add_midi(dict(kind=kind,note=60,channel=1,velocity=80,timestamp_s=stamp))
    events=[dict(key_id=key,event_type=kind,timestamp_s=stamp,dispatch_host_s=out,first_evidence_s=first,
                 finger_candidate=candidate,detector="fast_rule")
            for key,kind,first,stamp,out,candidate in [
                ("C4","KEY_DOWN",10.25,10.30,10.38,"Right middle"),("C4","KEY_UP",10.50,10.55,10.60,"Right middle"),
                ("D4","KEY_DOWN",10.85,10.85,10.87,None),("D4","CANCEL",None,10.95,10.97,None)]]
    (path/"live_events.jsonl").write_text("".join(json.dumps(e)+"\n" for e in events),encoding="utf-8")
    (path/"summary.json").write_text(json.dumps(dict(completed=True,play_frames=21,live_event_count=4)))
    return events


class LiveMetricTests(unittest.TestCase):
    def test_actual_emission_is_scored_separately_and_phase_attributed_by_ground_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            write_take(path)
            r=evaluate_live(path)
            self.assertTrue(r["scored"],r["issues"])
            self.assertEqual(r["scores"]["confirmation"]["KEY_DOWN"]["matched"],1)
            self.assertEqual(r["scores"]["dispatch"]["KEY_DOWN"]["missed"],1)
            self.assertEqual(r["scores"]["dispatch"]["KEY_DOWN"]["extra"],2)
            self.assertEqual(r["scores"]["dispatch"]["KEY_UP"]["matched"],1)
            self.assertEqual(r["scores"]["confirmation"]["KEY_DOWN"]["by_phase"]["rest"]["matched"],1)
            self.assertAlmostEqual(r["diagnostic_timing"]["edges"]["KEY_DOWN"]["paired_minus_midi_ms"]["dispatch"]["signed_p50"],190.)
            self.assertEqual(r["quiet"]["per_key"]["D4"]["extra_downs"],1)
            self.assertEqual(r["quiet"]["per_key"]["C4"]["extra_downs"],0)
            self.assertEqual(r["cancelled_by_key"],{"D4":1})
            self.assertEqual(r["missing_device_indices_inside_performance"],20)
            self.assertEqual(r["timing"]["KEY_DOWN"]["unique_finger_candidates"],1)
            self.assertFalse(r["independent_finger_labels"])

    def test_missing_log_midi_or_incomplete_take_have_no_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            write_take(path,with_midi=False)
            (path/"live_events.jsonl").unlink()
            (path/"summary.json").write_text('{"completed":false,"play_frames":21}')
            result=evaluate_live(path)
            self.assertFalse(result["scored"])
            self.assertIsNone(result["scores"])
            self.assertIsNone(result["quiet"])
            self.assertTrue(result["partial"])
            self.assertIn("Missing live_events.jsonl",result["issues"])

    def test_malformed_and_truncated_log_do_not_become_misses(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            rows=write_take(path)
            rows[0]["dispatch_host_s"]=10.
            (path/"live_events.jsonl").write_text(json.dumps(rows[0])+"\n{")
            result=evaluate_live(path)
            self.assertFalse(result["scored"])
            self.assertTrue(any("Line 1:" in s for s in result["issues"]))
            self.assertTrue(any("count disagrees" in s for s in result["issues"]))

    def test_complete_empty_log_counts_as_real_missed_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            write_take(path)
            (path/"live_events.jsonl").write_text("")
            (path/"summary.json").write_text('{"completed":true,"play_frames":21,"live_event_count":0}')
            r=evaluate_live(path)
            self.assertTrue(r["scored"],r["issues"])
            self.assertEqual(r["scores"]["dispatch"]["KEY_DOWN"]["missed"],1)
            self.assertEqual(r["scores"]["dispatch"]["KEY_UP"]["missed"],1)
