import unittest
from mlpiano.challenge_comparison import chord_metrics


class ChallengePairsTest(unittest.TestCase):
    def test_native_intervals_and_cancelled_camera_release(self):
        ref = [("D","KEY_DOWN",1.),("E","KEY_DOWN",1.08),("D","KEY_UP",1.28),("E","KEY_UP",1.36),
               ("D","KEY_DOWN",1.6),("D","KEY_UP",1.9)]
        pr = [(n,k,t+.075) for n,k,t in ref]
        ok = chord_metrics(ref,pr,min_overlap=.12,max_gap=.25)
        self.assertEqual((ok["qualifying_pairs"],ok["paired_both_complete_cycles"],ok["camera_intervals_overlap"]),(1,1,1))
        pr[2] = ("D","CANCEL",1.355)
        lost = chord_metrics(ref,pr,min_overlap=.12,max_gap=.25)
        self.assertEqual((lost["paired_both_presses"],lost["paired_both_complete_cycles"],lost["camera_intervals_overlap"]),(1,0,0))

    def test_two_timely_onsets_do_not_alone_show_a_held_chord(self):
        ref = [("D","KEY_DOWN",1.),("E","KEY_DOWN",1.03),("D","KEY_UP",1.18),("E","KEY_UP",1.21)]
        pr = [("D","KEY_DOWN",.95),("D","KEY_UP",1.10),("E","KEY_DOWN",1.13),("E","KEY_UP",1.25)]
        result = chord_metrics(ref,pr,min_overlap=.12,max_gap=.25)
        self.assertEqual(result["paired_both_complete_cycles"],1)
        self.assertEqual(result["camera_intervals_overlap"],0)
