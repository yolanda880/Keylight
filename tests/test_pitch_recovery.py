import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from mlpiano.pitch_recovery import A49_INPUT, NaturalPitchRecovery, PairedLanes
from mlpiano.surfaces import calibrate_layout


def key(lane):
    return SimpleNamespace(note=f"W{lane}", lane=lane, key_type="white")


def contact(lane, pitch, start, channel=1):
    times = (("KEY_DOWN", start), ("KEY_UP", start + .27))
    camera = [dict(key_id=f"W{lane}", event_type=k, timestamp_s=t+.09) for k,t in times]
    midi = [dict(note=pitch, kind=k, channel=channel, timestamp_s=t) for k,t in times]
    return camera, midi


class PitchRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.keys = [key(i) for i in range(-12, 16)]
        temp = self.enterContext(TemporaryDirectory())
        self.paired, self.player = Path(temp)/"paired.json", Path(temp)/"player.json"
        with np.load(Path(__file__).parent/"fixtures/komplete_dark_empty.npz") as fixture:
            self.profile = calibrate_layout(fixture["bgr"], fixture["depth_mm"])

    def recovery(self, *, game_octaves=0):
        return self.enterContext(NaturalPitchRecovery(self.keys, self.profile, self.paired, self.player,
                                                     game_octaves=game_octaves))

    def test_distinct_paired_contacts_save_a_reusable_anchor(self):
        self.enterContext(patch("mlpiano.pitch_recovery.list_inputs", return_value=[(3, A49_INPUT)]))
        reader = Mock()
        reader.name = A49_INPUT
        constructor = self.enterContext(patch("mlpiano.pitch_recovery.MidiInput"))
        constructor.return_value.__enter__.return_value = reader
        recovery = self.recovery()
        for i,(lane,pitch) in enumerate(((1,60),(1,60),(4,65))):
            camera, midi = contact(lane, pitch, 1.+i)
            reader.drain.return_value = midi
            result = recovery.update(1.8+i, camera)
            if i < 2:
                self.assertIsNone(result)
        self.assertEqual(result["anchor_midi"], 60)
        self.assertEqual(json.loads(self.paired.read_text())["midi_anchor_channel"], 1)
        self.assertFalse(self.player.exists())
        constructor.assert_called_once_with(3)
        reader.close.assert_called_once()

    def test_live_midi_reports_the_actual_pitch_with_the_game_octave_already_applied(self):
        recovery = self.recovery(game_octaves=1)
        reader = Mock()
        reader.name = A49_INPUT
        recovery.reader = reader
        for lane, pitch in ((1, 72), (2, 74)):
            camera, midi = contact(lane, pitch, float(lane))
            reader.drain.return_value = midi
            reference = recovery.update(lane + .8, camera)
        for saved in (reference, json.loads(self.paired.read_text())):
            self.assertEqual((saved["anchor_midi"], saved["game_octaves"]), (72, 1))
            self.assertEqual([stroke["midi_number"] for stroke in saved["paired_strokes"]], [72, 74])

    def test_disjoint_notes_cancels_chords_and_conflicting_octaves_do_not_verify(self):
        pairing = PairedLanes(self.keys)
        camera,midi = contact(1,60,1.)
        self.assertIsNone(pairing.update(2., camera, []))
        self.assertIsNone(pairing.update(3., [], midi))
        for t in (4.,5.):
            c1,m1 = contact(1,60,t)
            c2,m2 = contact(2,62,t+.01)
            camera = sorted(c1+c2, key=lambda r:r["timestamp_s"])
            midi = sorted(m1+m2, key=lambda r:r["timestamp_s"])
            self.assertIsNone(pairing.update(t+1.,camera,midi))
        self.assertFalse(pairing.evidence)
        camera,midi = contact(1,60,6.)
        camera[-1]["event_type"]="CANCEL"
        self.assertIsNone(pairing.update(7.,camera,midi))
        self.assertFalse(pairing.evidence)
        self.assertIsNone(pairing.update(9., *contact(1,60,8.)))
        self.assertIsNone(pairing.update(10., *contact(2,74,9.)))

    def test_player_reference_without_midi_is_saved_separately_and_restored(self):
        ports = self.enterContext(patch("mlpiano.pitch_recovery.list_inputs", return_value=[(1,"Other device")]))
        ctor = self.enterContext(patch("mlpiano.pitch_recovery.MidiInput"))
        recovery = self.recovery(game_octaves=1)
        for i,lane in enumerate((1,2,1)):
            camera,_ = contact(lane,0,1.+.48*i)
            result = recovery.update(1.4+.48*i,camera)
        self.assertEqual(recovery.message, "Keyboard pitch confirmed.")
        self.assertEqual(result["anchor_midi"],60)
        self.assertNotIn("game_octaves", result)
        self.assertEqual(len(result["player_reference"]),3)
        self.assertFalse(self.paired.exists())
        self.assertTrue(self.player.is_file())
        self.assertEqual(self.recovery().update(10.,[])["anchor_midi"],60)
        ports.assert_called_once()
        ctor.assert_not_called()

    def test_camera_only_setup_acknowledges_each_down_and_release_while_player_reads(self):
        self.enterContext(patch("mlpiano.pitch_recovery.list_inputs", return_value=[]))
        recovery = self.recovery(game_octaves=1)
        self.assertIsNone(recovery.update(1., []))
        self.assertIn("1/3", recovery.message)
        for step, (lane, name) in enumerate(((1, "C5"), (2, "D5"), (1, "C5"))):
            # Pitch setup allows the player to read the next instruction at their own pace.
            events, _ = contact(lane, 0, 2. + step * 8.)
            self.assertIsNone(recovery.update(events[0]["timestamp_s"], events[:1]))
            self.assertIn(f"{name} detected", recovery.message)
            result = recovery.update(events[1]["timestamp_s"], events[1:])
            if step < 2:
                self.assertIsNone(result)
                self.assertIn(f"{name} released", recovery.message)
                self.assertIn(f"{step + 2}/3", recovery.message)
            else:
                self.assertEqual(result["anchor_midi"], 60)

    def test_wrong_tune_or_impossible_keyboard_extent_cannot_verify_without_midi(self):
        self.enterContext(patch("mlpiano.pitch_recovery.list_inputs", return_value=[]))
        recovery = self.recovery()
        for i,lane in enumerate((1,3,1, 8,9,8, 2,3,2)):
            camera,_ = contact(lane,0,1.+i)
            self.assertIsNone(recovery.update(1.5+i,camera))
        self.assertFalse(self.player.exists())
