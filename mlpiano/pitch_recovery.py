"""One-time absolute pitch confirmation from independent contacts on the fixed A49."""
from dataclasses import dataclass
from datetime import datetime, timezone
import json

from .acquisition import MidiInput, list_inputs
from .live_anchor import restore_pitch
from .surfaces import ANCHOR_LANE, _name, _pitch_at
from .wide_trial import LIVE, save


A49_INPUT = "KOMPLETE KONTROL A49 MIDI"


@dataclass(frozen=True)
class Stroke:
    key: object
    start: float
    end: float


class IsolatedStrokes:
    """Keep completed single-key holds. A chord or lost release cannot label a lane."""
    def __init__(self):
        self.held = {}
        self.completed = []

    def feed(self, key, edge, stamp):
        if edge == "KEY_DOWN":
            if self.held:
                for other in self.held:
                    self.held[other] = None
                self.held[key] = None
            else:
                self.held[key] = stamp
        elif edge in ("KEY_UP", "CANCEL"):
            start = self.held.pop(key, None)
            if edge == "KEY_UP" and start is not None and stamp > start:
                self.completed.append(Stroke(key, start, stamp))


class PairedLanes:
    # Host timestamps share perf_counter. Current camera down/up confirmations
    # typically trail the MIDI callbacks; allow either order around a frame.
    LEAD = .060
    LAG = .220

    def __init__(self, keys):
        self.lanes = {k.note: k.lane for k in keys if k.key_type == "white"}
        self.camera, self.midi = IsolatedStrokes(), IsolatedStrokes()
        self.anchor = None
        self.evidence = {}
        self.examined_until = float("-inf")

    def compatible(self, camera, midi):
        return (-self.LEAD <= camera.start-midi.start <= self.LAG and
                -self.LEAD <= camera.end-midi.end <= self.LAG)

    def update(self, stamp, camera_events, midi_events):
        for e in camera_events:
            if e["key_id"] in self.lanes:
                self.camera.feed(self.lanes[e["key_id"]], e["event_type"], e["timestamp_s"])
        for e in midi_events:
            self.midi.feed((e["channel"], e["note"]), e["kind"], e["timestamp_s"])

        # Both release timestamps must be available before accepting a match,
        # including any other stroke that could have shared the same label.
        cutoff = stamp - self.LEAD - self.LAG - .04
        completed = self.camera.completed
        for c in completed:
            if not self.examined_until < c.end <= cutoff:
                continue
            matches = [m for m in self.midi.completed if self.compatible(c, m)]
            if len(matches) != 1:
                continue
            m = matches[0]
            if sum(self.compatible(other, m) for other in completed) != 1:
                continue
            channel, pitch = m.key
            anchor = pitch - _pitch_at(c.key, 0)
            if not (0 <= anchor <= 120 and anchor % 12 == 0):
                continue
            if any(not 0 <= _pitch_at(lane, anchor) <= 127 for lane in self.lanes.values()):
                continue
            if self.anchor != (channel, anchor):
                self.evidence.clear()
                self.anchor = (channel, anchor)
            self.evidence[c.key] = dict(lane=c.key, midi_number=pitch,
                                        camera_down=c.start, camera_up=c.end,
                                        midi_down=m.start, midi_up=m.end)
            if len(self.evidence) >= 2:
                return self.anchor
        # Keep a short overlap for ambiguity checks across update boundaries.
        # Once a stroke has aged past cutoff it must not contribute another vote.
        self.camera.completed = [c for c in completed if c.end > cutoff - self.LAG - self.LEAD]
        self.midi.completed = [m for m in self.midi.completed if m.end > cutoff - self.LAG]
        self.examined_until = cutoff
        return None


class PlayerMiddleC:
    """Locate the keybed center in the A49's nominal geometry (middle key 60)."""
    def __init__(self, keys, game_octaves=0):
        self.lanes = {k.note: k.lane for k in keys if k.key_type == "white"}
        self.middle = _name(60 + 12 * game_octaves)
        self.neighbor = _name(62 + 12 * game_octaves)
        self.candidates = {}
        for lane in self.lanes.values():
            anchor = 60 - _pitch_at(lane, 0)
            if 0 <= anchor <= 120 and anchor % 12 == 0 and all(
                36 <= _pitch_at(other, anchor) <= 84 for other in self.lanes.values()
            ) and lane + 1 in self.lanes.values():
                self.candidates[lane] = anchor
        self.strokes = IsolatedStrokes()
        self.sequence = []
        self.message = self.instruction()

    def instruction(self):
        if not self.candidates:
            return "Cannot locate the middle keys. Clear the keyboard and press R in the camera window."
        if not self.sequence:
            return f"1/3  Press the middle white key ({self.middle})."
        if len(self.sequence) == 1:
            return f"2/3  {self.middle} released. Press the next higher white key ({self.neighbor})."
        return f"3/3  {self.neighbor} released. Press {self.middle} again."

    def expected_lanes(self):
        if not self.sequence:
            return self.candidates.keys()
        return (self.sequence[0].key + int(len(self.sequence) == 1),)

    def update(self, camera_events):
        for e in camera_events:
            lane = self.lanes.get(e["key_id"])
            if lane is None:
                continue
            edge = e["event_type"]
            if edge == "CANCEL" or (edge == "KEY_DOWN" and self.strokes.held):
                self.sequence.clear()
                self.message = f"Release all keys. {self.instruction()}"
            elif edge == "KEY_DOWN":
                if lane in self.expected_lanes():
                    note = self.neighbor if len(self.sequence) == 1 else self.middle
                    self.message = f"{note} detected. Release the key."
                else:
                    self.message = f"Detected {e['key_id']}. {self.instruction()}"
            self.strokes.feed(lane, edge, e["timestamp_s"])
            if not self.strokes.completed:
                continue
            c = self.strokes.completed.pop()
            if lane in self.expected_lanes():
                self.sequence.append(c)
                if len(self.sequence) == 3:
                    self.message = "Keyboard pitch confirmed."
                    return self.candidates[lane]
            else:
                # A repeated, individually released middle key starts a fresh attempt.
                self.sequence = [c] if lane in self.candidates else []
            self.message = self.instruction()
        return None


class NaturalPitchRecovery:
    def __init__(self, keys, profile, path=LIVE/"pitch-anchor.json", player_path=None, *, game_octaves=0):
        self.keys, self.profile, self.path = keys, profile, path
        self.player_path = player_path or LIVE.parent/"game"/"player-pitch-anchor.json"
        self.game_octaves = game_octaves
        self.reader = None
        self.pairing = PairedLanes(keys)
        self.player = PlayerMiddleC(keys, game_octaves)
        self.retry_at = 0.
        self.confirmed = None
        self.message = "Checking the A49 pitch reference..."

    def __enter__(self):
        if restore_pitch(self.profile, self.player_path) is not None:
            self.confirmed = json.loads(self.player_path.read_text(encoding="utf-8"))
        return self

    def close(self):
        if self.reader is not None:
            self.reader.close()
            self.reader = None

    def __exit__(self, *_):
        self.close()

    def update(self, stamp, camera_events):
        if self.confirmed is not None:
            return self.confirmed
        if self.profile.get("anchor_pitch_class") != "C" or self.profile.get("anchor_lane") != ANCHOR_LANE:
            self.message = "Waiting for a measured C group. Clear the visible keyboard."
            return None
        if self.reader is None and stamp >= self.retry_at:
            self.retry_at = stamp + 2.
            ports = [i for i, name in list_inputs() if name == A49_INPUT]
            if len(ports) == 1:
                try:
                    self.reader = MidiInput(ports[0]).__enter__()
                except (ValueError, OSError, RuntimeError):
                    pass
            if self.reader is not None:
                self.player = PlayerMiddleC(self.keys, self.game_octaves)
                self.message = "Pitch setup: play and release two different white keys, one at a time."
        if self.reader is None:
            anchor = self.player.update(camera_events)
            self.message = self.player.message
            if anchor is None:
                return None
            self.confirmed = dict(pitch_verified=True, setup_profile=self.profile, anchor_midi=anchor,
                                  captured_at=datetime.now(timezone.utc).isoformat(),
                                  reference="Player identified the middle white key, its right neighbor, and the middle key again",
                                  player_reference=[dict(lane=c.key, camera_down=c.start, camera_up=c.end)
                                                    for c in self.player.sequence])
            # A player reference is specific to gameplay; labelled MIDI studies
            # must continue to use their independently verified contact channel.
            save(self.player_path, self.confirmed)
            return self.confirmed
        midi_events = self.reader.drain()
        if any(e["kind"] == "MIDI_ERROR" for e in midi_events):
            self.close()
            self.pairing = PairedLanes(self.keys)
            self.message = "The A49 pitch reference disconnected. Reconnecting..."
            return None
        result = self.pairing.update(stamp, camera_events, midi_events)
        if not result:
            if self.pairing.evidence:
                self.message = "One white key matched. Play and release a different white key."
            return None
        channel, anchor = result
        self.confirmed = dict(pitch_verified=True, setup_profile=self.profile, anchor_midi=anchor,
                              midi_anchor_channel=channel, input_device=self.reader.name, game_octaves=self.game_octaves,
                              captured_at=datetime.now(timezone.utc).isoformat(),
                              reference="Two distinct white lanes with paired camera displacement and MIDI down/up",
                              paired_strokes=list(self.pairing.evidence.values()))
        self.close()
        save(self.path, self.confirmed)
        return self.confirmed
