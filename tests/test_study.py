import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from mlpiano.acquisition import Frame
from mlpiano.archive import read_midi, replay
from mlpiano.study import BackToPreview, ROLES, _anchor, load_protocol, midi_coverage, run_live_study
from mlpiano.surfaces import Baseline, calibrate_layout, load_keys
from mlpiano.white_layout import apply_adjustments, default_adjustments


def edge(t, midi, pressed, channel=1):
    return {"kind":"KEY_DOWN" if pressed else "KEY_UP","channel":channel, "note":midi,
            "timestamp_s":t,"driver_ms":int(t*1000),"velocity":80 if pressed else 0}


def key(name, midi):
    return {"note":name,"midi":midi,"key_type":"white"}


class StudyTests(unittest.TestCase):
    def test_preassigned_cues_and_duration(self):
        plans=load_protocol()
        self.assertEqual(tuple(plans),ROLES)
        for plan in plans.values():
            self.assertEqual(sum(item[1] for item in plan),64)
            self.assertEqual(plan[0][0],"rest")
            self.assertEqual(plan[-1][0],"clear")
        self.assertNotEqual(plans["train"],plans["test"])

    def test_midi_coverage_respects_wrong_notes_channel_and_crossing_contacts(self):
        events=[edge(.4,62,True),edge(1.3,62,False),edge(1.8,62,True),edge(1.82,65,True),
                edge(1.98,62,False),edge(2.02,65,False),edge(2.12,62,True),edge(3.2,62,False),
                edge(2.8,72,True),edge(2.9,72,False),edge(2.8,67,True,2),edge(2.9,67,False,2)]
        data=midi_coverage(events,1,[key("D4",62),key("F4",65),key("G4",67)],
                           [(0,"hold"),(1,"rest"),(1.6,"chord")],4,label_ok=True)
        self.assertEqual(data["complete_cycles"],{"D4":3,"F4":1,"G4":0})
        self.assertEqual(data["missing_pitches"],["G4"])
        self.assertEqual(data["quiet_prompt_overlapping_contacts"],{"rest":1})
        self.assertEqual(data["long_holds"],1)
        self.assertEqual(data["chord_pairs"],1)
        self.assertEqual(data["repeated_pairs"],1)
        self.assertEqual(data["other_midi_notes"],{72:1})
        self.assertEqual(data["other_channels"],{2:1})

    def test_idle_hand_and_empty_midi_do_not_start_take(self):
        target=SimpleNamespace(note="C4")
        f=SimpleNamespace(timestamp_s=100.)
        cam,midi=Mock(),Mock()
        cam.read.return_value=f
        midi.drain.return_value=[]
        moving={"C4":{"reliable":True,"delta_mm":7.,"noise_mm":0.}}
        with (patch("mlpiano.study.Dashboard"), patch("mlpiano.study.SurfaceExtractor"),
              patch("mlpiano.trial.publish"), patch("mlpiano.trial.observe",return_value=([],None,moving)),
              patch("mlpiano.study._show",side_effect=[None,None,BackToPreview("user ended")])):
            with self.assertRaises(BackToPreview):
                _anchor(cam,midi,None,[target],None,1)
        self.assertEqual(midi.drain.call_count,3)

    def test_three_archives_keep_separate_baselines_and_split_ids(self):
        fixture=Path(__file__).parent/"fixtures/komplete_dark_empty.npz"
        with np.load(fixture) as file:
            bgr,depth=file["bgr"],file["depth_mm"]
        profile=calibrate_layout(bgr,depth)
        auto=load_keys(bgr,profile=profile)
        adjustments=default_adjustments(auto)
        relative=apply_adjustments(auto,adjustments,profile)
        base=Baseline.from_frames([depth]*3)

        class Camera:
            description={"source":"test fixture repeated; synthetic clock"}
            tick=0
            def read(self):
                self.tick+=1
                return Frame(bgr,depth,self.tick*.1,{"depth_frame_index":self.tick})

        cam=Camera()
        midi=Mock(name="Synthetic reference")
        midi.name="synthetic"
        midi.start_bracket_s=[0,0]
        baseline_timestamps=[]
        def baseline(*args):
            frames=[cam.read() for _ in range(4)]
            baseline_timestamps.append([f.timestamp_s for f in frames])
            return frames,profile,adjustments,relative,base

        plan=[["rest",.2,"Quiet"],["clear",.2,"Lift hand"]]
        stub=Mock()
        stub.__enter__=lambda self:self
        stub.__exit__=lambda self,*_:None
        stub.observe.return_value=([],np.zeros_like(depth,dtype=bool))
        with tempfile.TemporaryDirectory() as tmp:
            with (patch("mlpiano.study._select_midi",return_value=midi),
                  patch("mlpiano.study._baseline",side_effect=baseline),
                  patch("mlpiano.study._anchor",return_value=(1,60)) as anchor,
                  patch("mlpiano.study.HandTracker",return_value=stub),
                  patch("mlpiano.study.load_protocol",return_value={role:plan for role in ROLES}),
                  patch("mlpiano.study._show"),patch("mlpiano.trial.publish")):
                midi.drain.return_value=[]
                result=run_live_study(cam,stub,auto,profile,output=tmp)
            self.assertTrue(result["completed"])
            self.assertEqual(anchor.call_count,3)
            self.assertEqual(len(set(result["sessions"])),3)
            for i,(role,folder) in enumerate(zip(ROLES,result["sessions"])):
                folder=Path(folder)
                m=json.loads((folder/"manifest.json").read_text())
                self.assertEqual(m["source_session_id"],folder.name)
                self.assertEqual(m["split"],role)
                self.assertEqual(m["study_id"],result["study_id"])
                self.assertFalse(m["phase_cues_are_labels"])
                self.assertTrue((folder/"live_events.jsonl").exists())
                self.assertEqual(read_midi(folder),[])
                summary=json.loads((folder/"summary.json").read_text())
                self.assertEqual(summary["live_frame_count"],summary["audit"]["performance_frames"])
                self.assertEqual(summary["live_event_count"],0)
                self.assertTrue(summary["live_events_complete"])
                self.assertEqual(summary["midi_after_final_frame"],[])
                self.assertEqual([f.timestamp_s for f in replay(folder) if f.analysis["phase"]=="baseline"],
                                 baseline_timestamps[i])
                self.assertFalse(result["coverage"][i]["midi_integrity_ok"])
                self.assertEqual(len(result["coverage"][i]["missing_pitches"]),5)


if __name__ == "__main__":
    unittest.main()
