"""Observe a fresh, live press and release after the camera or keyboard moves."""


class PlacementCheck:
    def __init__(self, keys):
        whites = sorted((k for k in keys if k.key_type == "white"), key=lambda k: k.lane)
        self.notes = [k.note for k in whites]
        self.target = self.notes[len(self.notes) // 2]
        self.stage = "clear_keys"
        self.clear_since = None
        self.last_frame = None
        self.last_mapped = None
        self.down_s = None
        self.up_s = None
        self.finger_seen_at_press = False
        self.visible_keys = []
        self.mapped_fingers = 0
        self.other_downs = 0

    @property
    def instruction(self):
        return {
            "clear_keys": "Placement check: lift your hand off the five outlines for a moment.",
            "press": f"Place a fingertip inside {self.target}, the middle outline. Press once and release.",
            "release": f"Release {self.target} and let the key return.",
            "complete": "Placement verified: five key surfaces, mapped fingertip, press and release. Play freely.",
        }[self.stage]

    def update(self, frame, hands, features, events):
        if self.stage == "complete":
            return
        stamp = frame.timestamp_s
        if self.last_frame is not None and stamp - self.last_frame > .3:
            self.clear_since = self.last_mapped = None
            if self.stage == "release":
                self.stage = "press"
                self.down_s = None
                self.finger_seen_at_press = False
        self.last_frame = stamp
        self.visible_keys = [n for n in self.notes if features.get(n, {}).get("reliable")]
        fingers = [f for h in hands for f in h["fingers"] if f.get("mapped_note") in self.notes]
        self.mapped_fingers = len(fingers)
        if any(f["mapped_note"] == self.target for f in fingers):
            self.last_mapped = stamp
        if self.stage == "clear_keys":
            if hands or events or len(self.visible_keys) != len(self.notes):
                self.clear_since = None
                return
            if self.clear_since is None:
                self.clear_since = stamp
            if stamp - self.clear_since >= .5:
                self.stage = "press"
            return
        for event in events:
            note, kind = event["key_id"], event["event_type"]
            if note != self.target:
                self.other_downs += int(kind == "KEY_DOWN")
                continue
            if kind == "KEY_DOWN" and self.stage == "press":
                self.finger_seen_at_press = (self.last_mapped is not None and stamp - self.last_mapped <= .25)
                if self.finger_seen_at_press and note in self.visible_keys:
                    self.down_s = event["timestamp_s"]
                    self.stage = "release"
            elif self.stage == "release":
                if kind == "CANCEL":
                    self.down_s = None
                    self.finger_seen_at_press = False
                    self.stage = "press"
                elif kind == "KEY_UP" and event["timestamp_s"] > self.down_s and note in self.visible_keys:
                    self.up_s = event["timestamp_s"]
                    self.stage = "complete"

    def summary(self):
        return dict(stage=self.stage, target=self.target, visible_keys=self.visible_keys,
                    mapped_fingers=self.mapped_fingers, finger_seen_at_press=self.finger_seen_at_press,
                    down_s=self.down_s, up_s=self.up_s, other_downs=self.other_downs)
