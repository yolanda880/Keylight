import unittest
from mlpiano.hand_context_report import classify_hands, nearest_context, press_by_context


class HandContextTests(unittest.TestCase):
    def test_multiple_requires_distinct_mapped_white_keys(self):
        hand = {"fingers":[{"mapped_note":"D4"}, {"mapped_note":"D4"}, {"mapped_note":"F#4"}]}
        self.assertEqual(classify_hands([hand], {"D4","E4"}), "one_white_key_mapped")
        hand["fingers"].append({"mapped_note":"E4"})
        self.assertEqual(classify_hands([hand], {"D4","E4"}), "multiple_white_keys_mapped")
        self.assertEqual(nearest_context(2., [1.5,2.25], ["one","multi"]), "no_nearby_frame")

    def test_neighbor_activation_is_an_extra_and_missing_key_is_a_miss(self):
        events = [dict(key_id=n, event_type="KEY_DOWN", dispatch_host_s=t)
                  for n,t in [("D4",1.08),("E4",1.08)]]
        truth = [dict(note=n, kind="KEY_DOWN", timestamp_s=t) for n,t in [(62,1.),(64,1.80)]]
        groups = press_by_context({"D4":62, "E4":64}, events, truth, [1.,1.07,1.8],
                                  ["multi","multi","single"], .15)
        self.assertEqual(groups["multi"]["matched"],1)
        self.assertEqual(groups["multi"]["extra"],1)
        self.assertEqual(groups["single"]["missed"],1)
