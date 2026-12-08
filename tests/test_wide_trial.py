from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from mlpiano.acquisition import Frame
from mlpiano.archive import read_midi
from mlpiano.forest_data import load_take
from mlpiano.surfaces import Baseline, KeySurface
from mlpiano.wide_trial import FocusPerformance, Performance, measured_keys, record, rest_images


def keys():
    box = np.float32([[1,2],[9,2],[9,12],[1,12]])
    return [KeySurface(name, pitch, i+1, "white", "synthetic", box+i*10, box+i*10,
                       {"middle":box+i*10,"rear":box+i*10})
            for i,(pitch,name) in enumerate([(60,"C4"),(62,"D4")])]


def edge(t,pitch,down,channel=1):
    return dict(timestamp_s=t,note=pitch,kind="KEY_DOWN" if down else "KEY_UP",channel=channel)


def full_keys():
    from dataclasses import replace
    from mlpiano.surfaces import _name
    key=keys()[0]
    pitches=[p for p in range(38,85) if p%12 in (0,2,4,5,7,9,11)]
    return [replace(key,note=_name(p),midi=p,lane=i+1) for i,p in enumerate(pitches)]


class WideTrialTests(unittest.TestCase):
    def test_focus_chord_requires_two_observed_overlapping_contacts(self):
        g=FocusPerformance(full_keys(),"train",1)
        g.update(10.,[])
        self.assertEqual(g.phase(14.),"touch")
        g.update(16.7,[edge(16.05,65,True),edge(16.1,67,True),edge(16.3,67,False),edge(16.6,65,False)])
        self.assertEqual(g.index,0)  # accidental chord cannot verify the initial isolated F
        g.update(17.5,[edge(16.8,65,True),edge(17.,65,False),edge(17.1,67,True),edge(17.4,67,False)])
        self.assertEqual(g.target,"F4 + G4")
        g.update(18.25,[edge(17.6,65,True),edge(17.8,65,False),edge(17.9,67,True),edge(18.2,67,False)])
        self.assertEqual(g.index,2)  # rolling across keys
        g.update(19.3,[edge(18.5,65,True),edge(18.8,67,True),edge(19.15,65,False),edge(19.2,67,False)])
        self.assertEqual(g.index,2)  # overlap, but the second note began too late
        g.update(20.8,[edge(20.,65,True),edge(20.04,67,True),edge(20.45,65,False),edge(20.6,67,False)])
        self.assertEqual(g.index,3)
        self.assertAlmostEqual(g.accepted[-1]["overlap_s"],.41)
        self.assertEqual(g.accepted[-1]["pitches"],[65,67])

    def test_challenge_records_28_keys_plus_chords_with_complete_raw_and_reference(self):
        observed=full_keys()
        plan=FocusPerformance(observed,"test",1,challenge=True)
        self.assertEqual(len(plan.order),38)
        self.assertEqual(set(p[0] for p in plan.order[:28]),{k.midi for k in observed})
        with self.assertRaises(ValueError):
            FocusPerformance(observed,"train",1,challenge=True)
        rgb=np.zeros((32,40,3),np.uint8)
        depth=np.full((32,40),600,np.uint16)
        mask=np.zeros_like(depth,bool)
        class Source:
            tick=0
            description={"source":"simulated_challenge"}
            def read(self):
                self.tick+=1
                return Frame(rgb,depth,self.tick*.1,{"depth_frame_index":self.tick})
        cam=Source()
        # An unprompted black-key contact in the touch period must survive in the archive.
        edges=[edge(4.,61,True),edge(4.2,61,False)]
        for i,chord in enumerate(plan.order):
            t=6.3+i*.7
            edges += [edge(t+j*.02,p,True) for j,p in enumerate(chord)]
            edges += [edge(t+.4+j*.02,p,False) for j,p in enumerate(chord)]
        class Reference:
            name="Simulated reference"
            start_bracket_s=[0,0]
            def __init__(self):
                self.pending=edges.copy()
            def drain(self):
                due=[e for e in self.pending if e["timestamp_s"]<=cam.tick*.1]
                self.pending=self.pending[len(due):]
                return due
        base=([Frame(rgb,depth,-.2,{}),Frame(rgb,depth,-.1,{})],{},
              dict(midi_anchor_channel=1,anchor_midi=60),observed,{},None)
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/"take"
            live=Path(tmp)/"live"
            feat={k.note:{"reliable":False,"delta_mm":None} for k in observed}
            with (patch("mlpiano.wide_trial.LIVE",live),patch("mlpiano.wide_trial.poll_key",return_value=""),
                  patch("mlpiano.wide_trial.screen"),patch("mlpiano.wide_trial.cv2.imshow"),
                  patch("mlpiano.wide_trial.SurfaceExtractor"),patch("mlpiano.wide_trial.observe",return_value=([],mask,feat))):
                result=record(cam,None,Reference(),base,"test",output,challenge=True)
            self.assertTrue(result["completed"])
            self.assertTrue((live/"latest-challenge.json").exists())
            self.assertFalse((live/"latest-test.json").exists())
            self.assertEqual(len(result["verified_targets"]),38)
            self.assertEqual(result["missing_required_notes"],[])
            self.assertEqual(result["midi_coverage"]["other_midi_notes"],{61:1})
            self.assertEqual(result["live_event_count"],0)  # misses don't suppress actual MIDI
            self.assertEqual(read_midi(output),edges)
            self.assertEqual(load_take(output,"test").manifest["protocol"],"visible_challenge_v1")

    def test_median_and_individual_weak_surface_exclusion(self):
        from types import SimpleNamespace
        observed=keys()
        raw=np.full((32,40),620,np.uint16)
        raw[11:26,11:26]=0
        frames=[]
        for t,level in enumerate([120,10,120]):
            frames.append(Frame(np.full((32,40,3),level,np.uint8),raw.copy(),float(t),{}))
        base=Baseline.from_frames([f.depth_mm for f in frames])
        rgb,depth=rest_images(frames,base)
        self.assertEqual(int(rgb.min()),120)
        self.assertEqual(int(depth[17,17]),0)
        fake=SimpleNamespace(locate_visible_keys=lambda *args:(observed,{}))
        with patch.dict("sys.modules",{"mlpiano.wide_layout":fake}):
            actual,ev=measured_keys(frames,{"anchor_lane":1},None,base,rgb,depth)
        self.assertEqual([k.note for k in actual],["C4"])
        self.assertEqual(ev["baseline_excluded"],["D4"])
        self.assertEqual(ev["baseline_by_note"]["C4"]["usable_frames"],3)
        outline, = ev["unavailable_key_outlines"]
        self.assertEqual(outline['lane'], 2)
        self.assertEqual(outline['rgb_polygon'], observed[1].rgb_polygon.tolist())
        self.assertEqual(outline['depth_polygon'], observed[1].depth_polygon.tolist())

    def test_train_validation_and_test_have_each_pitch_per_pass(self):
        for role in ("train","validation","test"):
            g=Performance(keys(),role,1,2)
            self.assertEqual(sorted(g.order),[60,60,62,62])

    def test_brief_depth_dropout_at_an_edge_does_not_hide_a_measured_key(self):
        observed = keys()
        for lost, keep in ((1, True), (7, False)):
            with self.subTest(lost=lost):
                rgb = np.full((32, 40, 3), 120, np.uint8)
                frames = []
                for i in range(24):
                    depth = np.full(rgb.shape[:2], 620, np.uint16)
                    if i < lost:
                        depth[11:26, 11:26] = 0
                    frames.append(Frame(rgb, depth, i / 30., {}))
                base = Baseline.from_frames([f.depth_mm for f in frames])
                image, rest = rest_images(frames, base)
                with patch("mlpiano.wide_layout.locate_visible_keys", return_value=(observed, {})):
                    accepted, info = measured_keys(frames, {"anchor_lane": 1}, None, base, image, rest)
                self.assertEqual(any(k.lane == 2 for k in accepted), keep)
                self.assertEqual(info["baseline_by_note"]["D4"]["usable_frames"], 24 - lost)
                self.assertEqual(info["required_reliable_frames"], 20)

    def test_no_advancement_on_hint_wrong_channel_held_duplicate_or_old_contact(self):
        g=Performance(keys(),"train",1,1)
        g.update(10.0,[])
        g.update(13.1,[edge(12.9,60,True),edge(13.05,60,False)])
        g.update(13.6,[edge(13.2,62,True),edge(13.3,62,False),edge(13.35,60,True,2),edge(13.4,60,False,2)])
        self.assertEqual(g.index,0)
        g.update(13.8,[edge(13.7,60,True)])
        self.assertEqual(g.index,0)
        g.update(14.,[edge(13.9,60,False),edge(13.95,60,False)])
        self.assertEqual(g.index,1)
        self.assertFalse(g.update(14.9,[edge(14.4,62,True),edge(14.8,62,False)]))
        self.assertTrue(g.update(18.,[]))

    def test_archive_with_wrong_extra_notes_and_camera_misses_is_still_labelled(self):
        rgb=np.zeros((32,40,3),np.uint8)
        z=np.full((32,40),620,np.uint16)
        mask=np.zeros_like(z,bool)
        observed=keys()
        class Source:
            description={"source":"synthetic_test"}
            tick=0
            def read(self):
                self.tick+=1
                return Frame(rgb,z,round(self.tick*.1,3),{"depth_frame_index":self.tick})
        cam=Source()
        events=[edge(3.2,65,True),edge(3.3,65,False),edge(3.6,60,True),edge(3.9,60,False),
                edge(4.2,62,True),edge(4.6,62,False)]
        class Midi:
            name="Test MIDI"
            start_bracket_s=[0.,0.]
            pending=events.copy()
            def drain(self):
                due=[e for e in self.pending if e["timestamp_s"] <= cam.tick*.1]
                self.pending=[e for e in self.pending if e not in due]
                return due
        ref=dict(midi_anchor_channel=1,anchor_midi=60)
        data=([Frame(rgb,z,-.2,{}),Frame(rgb,z,-.1,{})],{},ref,observed,{},None)
        def no_motion(frame,*args):
            return [],mask,{k.note:{"delta_mm":0.,"noise_mm":.5,"reliable":False} for k in observed}
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/"synthetic_take"
            with (patch("mlpiano.wide_trial.LIVE",Path(tmp)/"live"),
                  patch("mlpiano.wide_trial.poll_key",return_value=""),
                  patch("mlpiano.wide_trial.cv2.imshow"),patch("mlpiano.wide_trial.screen"),
                  patch("mlpiano.wide_trial.SurfaceExtractor"),patch("mlpiano.wide_trial.observe",side_effect=no_motion)):
                result=record(cam,None,Midi(),data,"train",folder,passes=1)
            self.assertTrue(result["completed"])
            self.assertEqual(result["live_event_count"],0)
            self.assertEqual(read_midi(folder),events)
            self.assertEqual(result["midi_coverage"]["complete_cycles"],{"C4":1,"D4":1})
            self.assertEqual(result["midi_coverage"]["other_midi_notes"],{65:1})
            self.assertEqual([name for _,name in result["phase_starts_host_s"]],["rest","scale","clear"])
            take=load_take(folder,"train")
            self.assertEqual(take.manifest["source"],"synthetic_test")
            self.assertFalse(take.manifest["phase_cues_are_labels"])
            self.assertEqual(take.manifest["geometry_scope"],"visible_white_keys")
            with self.assertRaises(ValueError):
                load_take(folder,"test")


if __name__=="__main__":
    unittest.main()
