"""Offline candidate for neighboring-key responses and a hidden key front."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

from .fast_rules import FastRuleDetector, REGIONS
from .forest_data import load_take
from .rules import Evidence, compare_events

BASS_DEPTH_FIELDS = ("delta_mm", *(r + s for r in REGIONS for s in ("_delta_mm", "_q25_mm", "_q75_mm")))


def _clear_surface(row):
    return (row.get("reliable") and row.get("visible_fraction", 0) >= .75
            and row.get("occluded_fraction", 1) <= .10
            and row.get("local_foreground_pixels", 9) < 9
            and not row.get("candidate_finger_count") and not row.get("mapped_finger_count"))


class ContextCandidate(FastRuleDetector):
    """Use only already observed regional depth and optional finger association."""
    def __init__(self, pitch_by_note, *, contact_notes=()):
        super().__init__(pitch_by_note)
        ordered = sorted(pitch_by_note, key=pitch_by_note.get)
        self.neighbors = {n: [ordered[j] for j in (i-1,i+1) if 0 <= j < len(ordered)
                              and abs(pitch_by_note[n]-pitch_by_note[ordered[j]]) <= 2]
                          for i,n in enumerate(ordered)}
        self.suspect = {}
        self.contact_notes = frozenset(contact_notes)
        self.contact_at = {}
        self.unsupported_onset = {}
        self.clear_since = {}
        self.rest_shift = {}

    def _relative_bass_depth(self, features):
        # Estimate optical depth drift only from other resting, uncovered keys.
        # A held key can never learn its own displaced surface as a new rest.
        if not self.contact_notes:
            return features
        quiet = {}
        for note in self.contact_notes:
            row = features.get(note, {})
            delta = row.get("delta_mm")
            if (delta is not None and abs(delta) <= 5 and not self.machines[note].down
                    and _clear_surface(row)):
                quiet[note] = delta
        adjusted = dict(features)
        for note in self.contact_notes.intersection(features):
            others = [d for n, d in quiet.items() if n != note]
            if len(others) >= 3:
                center = median(others)
                cluster = [d for d in others if abs(d - center) <= 1.5]
                if len(cluster) >= 3 and len(cluster) > len(others) / 2:
                    self.rest_shift[note] = median(cluster)
            shift = self.rest_shift.get(note, 0.)
            if shift:
                row = dict(features[note])
                for field in BASS_DEPTH_FIELDS:
                    if row.get(field) is not None:
                        row[field] -= shift
                adjusted[note] = row
        return adjusted

    def _key_evidence(self, note, row, stamp, evidence):
        if note not in self.contact_notes:
            return evidence
        if row.get("mapped_finger_count", 0) or row.get("local_foreground_pixels", 0) >= 9:
            self.contact_at[note] = stamp
        if evidence.state == "up":
            self.unsupported_onset.pop(note, None)
        if self.machines[note].down:
            if evidence.state == "up" or not _clear_surface(row) or abs(row["delta_mm"]) > 5.:
                self.clear_since.pop(note, None)
            elif stamp - self.clear_since.setdefault(note, stamp) >= .85:
                # The surface is exposed with no local contact, yet there is
                # no trustworthy rebound. Let the existing lost-key timer send
                # a cancelled note_off instead of leaving this pitch latched.
                return Evidence("unknown")
            return evidence
        self.clear_since.pop(note, None)
        if evidence.state != "down":
            return evidence
        if stamp - self.contact_at.get(note, -float("inf")) > .15:
            self.unsupported_onset.setdefault(note, stamp)
            return Evidence("neutral")
        # A hand arriving over an already displaced surface isn't an onset.
        if stamp - self.unsupported_onset.get(note, stamp) > .15:
            return Evidence("neutral")
        self.unsupported_onset.pop(note, None)
        return evidence

    def _transition(self, machine, row, current, anchor, stamp):
        # A key travels less near the hinge. If front samples are hidden,
        # use the middle region for the magnitude gate; the original detector
        # still requires an independent rise on both measured regions.
        if not machine.down and set(current) == {"middle", "rear"}:
            row = dict(row, delta_mm=current["middle"][0])
        return super()._transition(machine, row, current, anchor, stamp)

    def update(self, stamp, features):
        cfg = self.config
        features = self._relative_bass_depth(features)
        observed = dict(features)
        for note, row in features.items():
            if note not in self.machines:
                continue
            delta = row.get("delta_mm") or 0.
            if (self.machines[note].down or delta < cfg["press_floor_mm"]
                    or row.get("mapped_finger_count", 0)):
                self.suspect.pop(note, None)
                continue
            neighbors = [features.get(n, {}) for n in self.neighbors[note]]
            competition = any((near.get("mapped_finger_count") or 0) > 0
                              and (near.get("delta_mm") or 0.) >= delta + cfg["transition_floor_mm"]
                              for near in neighbors)
            small_rear = all(row.get(p+"_delta_mm") is not None
                             and abs(row[p+"_delta_mm"]) <= cfg["transition_floor_mm"]
                             for p in ("middle","rear"))
            if competition and small_rear and note not in self.suspect:
                self.suspect[note] = stamp
            # A persisting neighboring chord can still confirm on later frames.
            if note in self.suspect and small_rear and stamp - self.suspect[note] < .085:
                observed[note] = dict(row,reliable=False)
        return super().update(stamp, observed)


def diagnostic(path):
    manifest = json.loads((path/"manifest.json").read_text(encoding="utf-8"))
    role = manifest.get("split")
    if role not in ("train","validation"):
        raise ValueError("Development-only comparison requires train or validation recordings.")
    take = load_take(path, role)
    scores = {}
    for name, detector in (("fast_rule",FastRuleDetector(take.notes)),("context_candidate",ContextCandidate(take.notes))):
        events = []
        for stamp, _, features in take.frames:
            events.extend(detector.update(stamp,features))
        scores[name] = compare_events(events, take.reference, take.notes, .150)
    return dict(session_id=take.group,role=role,scores=scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions",nargs="+",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    report = dict(scope="Post-hoc development replay. The two error cases informed the candidate. A new holdout is needed.",
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  sessions=[diagnostic(path) for path in args.sessions])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
