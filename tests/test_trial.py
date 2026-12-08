import unittest
from unittest.mock import patch, MagicMock

from mlpiano.trial import PitchAnchor, ROOT, read_plan, step_at, resume_monitor


def edge(kind, note):
    return {"kind":kind, "channel":1, "note":note}


class TrialTests(unittest.TestCase):
    def test_anchor_needs_complete_pair_and_camera_evidence_on_highlight(self):
        anchor=PitchAnchor()
        anchor.update([edge("KEY_DOWN",60)],False)
        self.assertIsNone(anchor.update([edge("KEY_UP",60)],False))
        anchor.update([edge("KEY_DOWN",62)],True)
        self.assertIsNone(anchor.update([edge("KEY_UP",62)],True))
        anchor.update([edge("KEY_DOWN",48)],False)
        anchor.update([],True)
        self.assertEqual(anchor.update([edge("KEY_UP",48)],False),(1,48))

    def test_missing_midi_does_not_label_a_held_hand(self):
        anchor=PitchAnchor()
        for _ in range(12):
            self.assertIsNone(anchor.update([],True))

    def test_each_cue_changes_on_boundary_and_recording_ends(self):
        for name in ("dark_pilot","feasibility"):
            plan=read_plan(ROOT/"configs"/(name+".json"))
            t=0
            for phase,sec,cue in plan:
                self.assertEqual(step_at(plan,t),(phase,sec,cue))
                t+=sec
            self.assertIsNone(step_at(plan,t))

    def test_reconnect_releases_old_read_and_reopens_camera(self):
        failed_camera=MagicMock()
        failed_camera.__enter__.return_value.read.side_effect=TimeoutError("USB input lost")
        next_camera=MagicMock()
        next_camera.__enter__.side_effect=KeyboardInterrupt
        with (patch("mlpiano.trial.Camera",side_effect=[failed_camera,next_camera]) as open_camera,
              patch("mlpiano.trial.cv2.namedWindow"),patch("mlpiano.trial.cv2.resizeWindow"),
              patch("mlpiano.trial.cv2.destroyAllWindows"),patch("mlpiano.trial.show"),
              patch("mlpiano.trial.publish"),patch("mlpiano.trial.time.sleep")):
            with self.assertRaises(KeyboardInterrupt):
                resume_monitor()
            self.assertEqual(open_camera.call_count,2)
            failed_camera.__exit__.assert_called_once()
