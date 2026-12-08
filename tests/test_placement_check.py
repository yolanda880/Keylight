from types import SimpleNamespace
import unittest

from mlpiano.placement_check import PlacementCheck


class PlacementTest(unittest.TestCase):
    def setUp(self):
        self.check = PlacementCheck([SimpleNamespace(key_type="white", note=f"W{i}", lane=i)
                                     for i in range(1, 6)])
        self.features = {n: {"reliable": True} for n in self.check.notes}

    def frame(self, time, note=None, edge=None, key="W3"):
        hands = [{"fingers": [{"mapped_note": note}]}] if note else []
        events = [{"event_type": edge, "key_id": key, "timestamp_s": time}] if edge else []
        self.check.update(SimpleNamespace(timestamp_s=time), hands, self.features, events)

    def clear(self):
        for t in (1., 1.2, 1.4, 1.6):
            self.frame(t)

    def test_current_surface_mapping_and_press_release(self):
        self.clear()
        self.frame(1.65, "W3")
        self.frame(1.7, "W3", "KEY_DOWN")
        self.frame(1.8, edge="KEY_UP")
        self.assertEqual(self.check.stage, "complete")
        self.assertEqual(self.check.summary()["up_s"], 1.8)

    def test_hidden_keys_or_different_finger_lane_do_not_verify(self):
        self.features["W1"]["reliable"] = False
        self.clear()
        self.assertEqual(self.check.stage, "clear_keys")
        self.features["W1"]["reliable"] = True
        for t in (2., 2.2, 2.4, 2.6):
            self.frame(t)
        self.frame(2.7, "W1", "KEY_DOWN")
        self.frame(2.8, "W3", "KEY_UP")
        self.assertEqual(self.check.stage, "press")

    def test_observation_gap_and_lost_key_cannot_count_as_release(self):
        self.clear()
        self.frame(1.7, "W3", "KEY_DOWN")
        self.frame(1.8, "W3", "CANCEL")
        self.assertEqual(self.check.stage, "press")
        self.frame(1.9, "W3", "KEY_DOWN")
        self.frame(3., edge="KEY_UP")
        self.assertIsNone(self.check.down_s)
        self.assertEqual(self.check.stage, "press")
