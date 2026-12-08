import unittest

import numpy as np

from mlpiano.surfaces import Baseline, KeySurface, SurfaceExtractor
from mlpiano.wide_candidate import ContextCandidate


def observed(delta, *, pixels=0, fingers=0):
    row = dict(reliable=True, delta_mm=delta, noise_mm=.5, visible_fraction=.9, occluded_fraction=.0,
               local_foreground_pixels=pixels, mapped_finger_count=fingers)
    for name in ("front_left", "front_right", "inner_left", "inner_right"):
        row[name + "_visible_fraction"] = .9
        row[name + "_delta_mm"] = delta
        row[name + "_q25_mm"] = delta - .25
        row[name + "_q75_mm"] = delta + .25
    return row


def replay(frames, *, guarded=True):
    detector = ContextCandidate({"D3": 50, "C4": 60}, contact_notes={"D3"} if guarded else ())
    events = []
    for stamp, bass, middle in frames:
        events.extend((event.key_id, event.event_type) for event in
                      detector.update(stamp, {"D3": bass, "C4": middle}))
    return events


class LowOctaveTest(unittest.TestCase):
    def test_empty_keys_with_apparent_displacement_only_guard_the_low_register(self):
        idle, away = observed(0), observed(6, pixels=8)
        middle_press = observed(6, fingers=1, pixels=28)
        frames = [(0., idle, idle), (.05, away, middle_press), (.1, away, middle_press), (.15, idle, idle)]
        self.assertEqual(replay(frames), [("C4", "KEY_DOWN"), ("C4", "KEY_UP")])
        before = replay(frames, guarded=False)
        self.assertIn(("D3", "KEY_DOWN"), before)
        self.assertIn(("D3", "KEY_UP"), before)

    def test_late_hover_over_displaced_empty_key_requires_return_to_rest(self):
        idle = observed(0)
        frames = [(0., idle, idle), (.05, observed(6), idle), (.12, observed(6), idle),
                  (.24, observed(6, pixels=40), idle), (.30, observed(6, fingers=1), idle),
                  (.34, idle, idle), (.38, observed(6, pixels=9), idle), (.42, idle, idle)]
        self.assertEqual(replay(frames[:6]), [])
        self.assertEqual(replay(frames), [("D3", "KEY_DOWN"), ("D3", "KEY_UP")])

    def test_recent_depth_contact_and_mapped_finger_allow_separate_taps(self):
        idle = observed(0)
        frames = [(0., observed(0, pixels=12), idle), (.06, observed(6), idle),
                  (.10, idle, idle), (.27, idle, idle),
                  (.32, observed(6, fingers=1), idle), (.36, idle, idle)]
        self.assertEqual(replay(frames), [("D3", "KEY_DOWN"), ("D3", "KEY_UP")] * 2)

    def test_expired_contact_does_not_cancel_a_visibly_held_key_before_release(self):
        idle = observed(0)
        frames = [(0., idle, idle), (.04, observed(6, fingers=1), idle)]
        frames.extend((i * .04, observed(6), idle) for i in range(2, 18))
        frames.extend([(.72, idle, idle), (.76, idle, idle)])
        self.assertEqual(replay(frames), [("D3", "KEY_DOWN"), ("D3", "KEY_UP")])

    def test_three_resting_neighbors_can_confirm_rebound_to_three_mm_drift(self):
        pitches = {"D3": 50, "E3": 52, "F3": 53, "G3": 55}
        detector = ContextCandidate(pitches, contact_notes=set(pitches))
        events = []
        for i, (drift, travel) in enumerate(((0, 0), (0, 0), (2, 8), (3, 8),
                                             (3, 0), (3, 0), (3, 8), (3, 0), (3, 0))):
            frames = {n: observed(drift) for n in pitches}
            frames["D3"] = observed(drift + travel, pixels=12 if travel else 0)
            events.extend(detector.update(i * .04, frames))
        self.assertEqual([(e.key_id, e.event_type) for e in events],
                         [("D3", "KEY_DOWN"), ("D3", "KEY_UP")] * 2)

    def test_isolated_stuck_plateau_cancels_once_and_waits_for_confirmed_rest(self):
        idle = observed(0)
        frames = [(0., idle, idle), (.04, observed(9, pixels=20), idle)]
        frames += [(i * .04, observed(3), idle) for i in range(2, 45)]
        frames += [(1.84, observed(9, fingers=1), idle), (1.88, observed(9, fingers=1), idle)]
        self.assertEqual(replay(frames), [("D3", "KEY_DOWN"), ("D3", "CANCEL")])
        frames += [(1.92, idle, idle), (1.96, idle, idle),
                   (2., observed(9, pixels=16), idle), (2.04, idle, idle)]
        self.assertEqual(replay(frames), [("D3", "KEY_DOWN"), ("D3", "CANCEL"),
                                         ("D3", "KEY_DOWN"), ("D3", "KEY_UP")])

    def test_sustained_bass_chord_survives_intermittent_tracking_for_four_seconds(self):
        pitches = {"D3": 50, "F3": 53}
        detector = ContextCandidate(pitches, contact_notes=set(pitches))
        events = []
        for i in range(120):
            travel = 9 if 1 <= i <= 112 else 0
            # Contact can disappear for about 0.4 seconds of a genuine chord.
            appeared = i % 10 == 1
            frames = {"D3": observed(travel, pixels=12 if appeared else 0),
                      "F3": observed(travel, fingers=int(appeared))}
            events.extend(detector.update(i * .04, frames))
        self.assertEqual([(e.key_id, e.event_type) for e in events],
                         [("D3", "KEY_DOWN"), ("F3", "KEY_DOWN"), ("D3", "KEY_UP"), ("F3", "KEY_UP")])

    def test_strong_depressed_surface_survives_several_seconds_without_contact(self):
        idle = observed(0)
        frames = [(0., idle, idle), (.04, observed(9, fingers=1), idle)]
        frames.extend((i * .04, observed(8), idle) for i in range(2, 113))
        self.assertEqual(replay(frames), [("D3", "KEY_DOWN")])
        frames.extend([(4.52, idle, idle), (4.56, idle, idle)])
        self.assertEqual(replay(frames), [("D3", "KEY_DOWN"), ("D3", "KEY_UP")])

    def test_registered_depth_foreground_requires_nearer_spatially_connected_pixels(self):
        def rectangle(x0, x1, y0, y1):
            return np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])

        outline = rectangle(4, 27, 4, 27)
        key = KeySurface("D3", 50, -12, "white", "test", outline, outline,
                         {"front_left": rectangle(4, 10, 4, 27),
                          "front_right": rectangle(21, 27, 4, 27)})
        rest = np.full((33, 33), 700, np.uint16)
        baseline = Baseline.from_frames([rest] * 3)
        extractor = SurfaceExtractor([key], baseline, contact_notes={"D3"})

        for offset, expected in ((7, 0), (-10, 0), (-18, 9)):
            frame = rest.copy()
            frame[12:15, 14:17] = 700 + offset
            frame[19, 18] = 0  # Missing depth never contributes a foreground pixel.
            frame[8, 8] = 660  # A single nearer speck should be removed by the 3x3 opening.
            self.assertEqual(extractor.measure(frame)["D3"]["local_foreground_pixels"], expected)


if __name__ == "__main__":
    unittest.main()
