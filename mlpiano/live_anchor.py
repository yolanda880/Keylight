"""Optional one-key pitch reference for a newly measured keyboard pose."""
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path

from .acquisition import MidiInput, list_inputs
from .display import Dashboard
from .white_layout import same_measured_group


def restore_pitch(profile, profile_path, manifest=None):
    """Prefer this preview's physical anchor (or its explicit invalidation)."""
    path = Path(profile_path)
    try:
        reference = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        reference = manifest
    except (OSError, ValueError):
        return None
    if not isinstance(reference, dict) or reference.get("pitch_verified") is not True:
        return None
    pitch = reference.get("anchor_midi")
    if type(pitch) is not int or not (0 <= pitch <= 120 and pitch % 12 == 0):
        return None
    if not same_measured_group(reference.get("setup_profile"), profile):
        return None
    return pitch


def measure_pitch(cam, tracker, relative_keys, extractor, profile, profile_path, *, expected_device=None):
    """Check a prompted physical W1 stroke; return to visual preview when skipped."""
    from .trial import PitchAnchor, observe, publish, requested, show

    ports = list_inputs()
    matching = [index for index, name in ports if name == expected_device]
    if len(matching) == 1:
        device = matching[0]
    elif len(ports) == 1:
        device = ports[0][0]
    else:
        return None

    target = next(k.note for k in relative_keys if k.key_type == "white" and k.lane == profile["anchor_lane"])
    with ExitStack() as resources:
        try:
            midi = resources.enter_context(MidiInput(device))
        except (OSError, RuntimeError, ValueError):
            return None
        anchor = PitchAnchor()
        anchor.message = f"Press and hold highlighted {target} for one second, then release."
        dashboard = Dashboard()
        start = None
        next_status = 0.
        while anchor.result is None:
            frame = cam.read()
            if start is None:
                start = frame.timestamp_s
            if requested("anchor-cancel") or frame.timestamp_s - start >= 60.:
                return None
            hands, mask, values = observe(frame, tracker, extractor, relative_keys)
            row = values[target]
            depressed = row["reliable"] and row["delta_mm"] > max(3., 3 * (row["noise_mm"] or 0.))
            inputs = midi.drain()
            if any(event["kind"] == "MIDI_ERROR" for event in inputs):
                return None
            anchor.update(inputs, depressed)
            if frame.timestamp_s >= next_status:
                publish("pitch_anchor", target=target, message=anchor.message, input_device=midi.name)
                next_status = frame.timestamp_s + 1.
            key = show(dashboard.draw(frame, relative_keys, hands, mask, values, anchor.message,
                                      "Pitch reference | B skips and returns to depth preview", anchor=target))
            if key in (ord("b"), ord("B")):
                return None

        channel, pitch = anchor.result
        reference = dict(pitch_verified=True, anchor_midi=pitch, midi_anchor_channel=channel,
                         input_device=midi.name, setup_profile=profile,
                         reference="Observed displacement of the highlighted key with paired MIDI down/up",
                         captured_at=datetime.now(timezone.utc).isoformat())
    path = Path(profile_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(reference, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)
    return pitch
