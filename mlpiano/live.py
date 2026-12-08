"""Camera-only key decisions and conservative finger candidates for the live display."""
from collections import deque
from dataclasses import asdict
import json
from pathlib import Path
import time

from .rules import DEFAULT_CONFIG, RuleDetector


PROJECT = Path(__file__).resolve().parents[1]
LIVE_CONFIG = PROJECT / "configs/live_detection.json"


class LiveDetection:
    def __init__(self, keys, config_path=LIVE_CONFIG, *, contact_notes=()):
        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        notes = [k.note for k in keys if k.key_type == "white"]
        self.mode = config["mode"]
        if self.mode == "baseline":
            rules = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
            self.detector = RuleDetector(notes, rules)
        elif self.mode == "fast_rule":
            from .fast_rules import FastRuleDetector
            self.detector = FastRuleDetector(notes)
        elif self.mode == "forest":
            from .forest import ForestDetector
            self.detector = ForestDetector.load(PROJECT/config["forest_model"], notes)
        elif self.mode == "context_rule":
            from .surfaces import _pitch_at
            from .wide_candidate import ContextCandidate
            # Only semitone intervals between measured lanes matter here.
            intervals = {k.note: _pitch_at(k.lane, 0) for k in keys if k.key_type == "white"}
            self.detector = ContextCandidate(intervals, contact_notes=contact_notes)
        elif self.mode == "neighbor_forest":
            from .neighbor_model import NeighborDetector
            self.detector = NeighborDetector.load(PROJECT/config["forest_model"], keys)
        else:
            raise ValueError(f"Unknown live detector: {self.mode}")
        self.history = deque(maxlen=7)
        self.held_fingers = {}
        self.last_events = []
        self.last_stamp = None
        self.press_count = 0

    def update(self, stamp, hands, features):
        # A finger is reported as a positional candidate only if it was the
        # unique mapped finger for this key on two consecutive observations.
        by_key = {}
        for hand in hands:
            for finger in hand["fingers"]:
                note = finger.get("mapped_note")
                if (note and not features[note].get("ambiguous_finger_assignment",True)
                        and hand["handedness"] in ("Left","Right")):
                    by_key[note] = (hand["track_id"], hand["handedness"], finger["name"])
        prior = self.history[-1] if self.history else None
        self.history.append((stamp, by_key))
        events = self.detector.update(stamp, features)
        emitted = time.perf_counter_ns()/1e9
        rows = []
        for event in events:
            note = event.key_id
            if event.event_type == "KEY_DOWN":
                self.press_count += 1
                finger = by_key.get(note)
                if not prior or stamp-prior[0]>.15 or prior[1].get(note)!=finger:
                    finger = None
                self.held_fingers[note] = " ".join(finger[1:]) if finger else None
            candidate = self.held_fingers.get(note)
            if event.event_type != "KEY_DOWN":
                self.held_fingers.pop(note, None)
            rows.append(dict(asdict(event),finger_candidate=candidate,dispatch_host_s=emitted,
                             detector=self.mode))
        if rows:
            self.last_stamp, self.last_events = stamp, rows
        return rows

    @property
    def states(self):
        return {note:machine.state for note,machine in self.detector.machines.items()}

    def message(self, stamp):
        if self.last_stamp is not None and stamp-self.last_stamp < 2.5:
            labels = []
            for row in self.last_events:
                kind = {"KEY_DOWN":"Down","KEY_UP":"Up","CANCEL":"Lost"}[row["event_type"]]
                finger = row["finger_candidate"]
                labels.append(f"{kind} {row['key_id']}" + (f" ({finger} nearby)" if finger else ""))
            return "  |  ".join(labels)
        held = [n for n,s in self.states.items() if s in ("PRESSED","HELD")]
        if held:
            return "Holding " + " + ".join(held)
        unknown = [n for n,s in self.states.items() if s=="UNKNOWN"]
        if unknown:
            return "Depth obscured: " + ", ".join(unknown)
        return "Play any outlined white key."
