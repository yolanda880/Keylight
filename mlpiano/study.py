"""Three preassigned, separately baselined five-finger performances in the live window."""
from bisect import bisect_right
from collections import Counter, deque
from datetime import datetime
import json
from pathlib import Path
import platform
import shutil

import numpy as np

from .acquisition import MidiInput, list_inputs
from .archive import audit_session, read_midi
from .display import Dashboard
from .hands import HandTracker
from .surfaces import SurfaceExtractor, calibrate_layout, load_keys
from .white_layout import apply_adjustments, read_adjustments, same_measured_group


ROOT = Path(__file__).resolve().parents[1]
ROLES = ("train", "validation", "test")


def load_protocol(path=None):
    data = json.loads(Path(path or ROOT/"configs/study.json").read_text(encoding="utf-8"))
    if set(data) != set(ROLES):
        raise ValueError("Study needs a train, validation and test plan")
    for role in ROLES:
        plan = data[role]
        names = [step[0] for step in plan]
        if (set(names) != {"rest", "touch", "scale", "focus", "hold", "repeat", "chord", "clear"}
                or len(names) != len(set(names)) or names[-1] != "clear"
                or any(len(step) != 3 or step[1] <= 0 or not step[2] for step in plan)):
            raise ValueError(f"Invalid performance plan for {role}")
    return data


def midi_coverage(events, channel, keys, phase_starts, end_s, *, label_ok):
    """Describe actual complete note contacts. Task names only locate windows."""
    pitches = {k["midi"]: k["note"] for k in keys if k["key_type"] == "white"}
    by_key = {name: [] for name in pitches.values()}
    starts = [t for t, _ in phase_starts]
    phase_counts = {phase: 0 for _, phase in phase_starts}
    down, other_keys, other_channels = {}, Counter(), Counter()
    for event in sorted(events, key=lambda e: e["timestamp_s"]):
        t, kind = event["timestamp_s"], event["kind"]
        if kind not in ("KEY_DOWN", "KEY_UP") or not starts or not starts[0] <= t <= end_s:
            continue
        note = event["note"]
        if event["channel"] != channel:
            if kind == "KEY_DOWN":
                other_channels[event["channel"]] += 1
            continue
        if note not in pitches:
            if kind == "KEY_DOWN":
                other_keys[note] += 1
            continue
        if kind == "KEY_DOWN":
            phase_counts[phase_starts[bisect_right(starts, t)-1][1]] += 1
            down.setdefault(note, t)
        elif note in down:
            by_key[pitches[note]].append((down.pop(note), t))
    spans = [(t, phase_starts[i+1][0] if i+1 < len(starts) else end_s, name)
             for i, (t, name) in enumerate(phase_starts)]
    cycles = [(a, b, name) for name, items in by_key.items() for a, b in items]
    quiet_contacts = {phase: sum(a < stop and b > start for a, b, _ in cycles)
                      for start, stop, phase in spans if phase in ("rest", "touch")}
    chords = 0
    for i, (a, b, note) in enumerate(cycles):
        for c, d, other in cycles[i+1:]:
            if note != other and abs(c-a) <= .12 and min(b,d)-max(a,c) >= .08:
                chords += 1
    repeats = sum(beg2-beg <= .65 for items in by_key.values() for (beg, _), (beg2, _) in zip(items, items[1:]))
    holds = sum(b-a >= 1. for a,b,_ in cycles)
    issues = []
    usable_reference = bool(label_ok and cycles)
    if not usable_reference:
        issues.append("Independent MIDI labels were unavailable or incomplete")
    missing = [note for note, items in by_key.items() if not items]
    if missing:
        issues.append("No complete MIDI contacts for " + ", ".join(missing))
    if not chords:
        issues.append("No two-key MIDI contact with at least 80 ms overlap and onsets within 120 ms")
    if not repeats:
        issues.append("No complete same-key repeat within 650 ms")
    if not holds:
        issues.append("No MIDI hold of at least one second")
    for phase, count in quiet_contacts.items():
        if count:
            issues.append(f"{phase} prompt had {count} actual key contact(s)")
    return dict(complete_cycles={name:len(v) for name,v in by_key.items()}, missing_pitches=missing,
                down_count_by_prompt=phase_counts, quiet_prompt_overlapping_contacts=quiet_contacts,
                long_holds=holds, repeated_pairs=repeats, chord_pairs=chords, other_midi_notes=dict(other_keys),
                other_channels=dict(other_channels), midi_integrity_ok=usable_reference, coverage_notes=issues,
                reference="Observed MIDI contacts on the physically anchored channel; cue text is not a label.")


class BackToPreview(Exception):
    """Stop study acquisition while keeping the existing camera and window."""


def _show(canvas):
    from .trial import show
    if show(canvas) in (ord("b"), ord("B")):
        raise BackToPreview("Returned to camera preview")


def _save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def _select_midi(cam, expected_device):
    from .trial import publish, screen
    next_scan, message = 0., "Connect the keyboard USB MIDI cable."
    while True:
        f = cam.read()
        if f.timestamp_s >= next_scan:
            inputs = list_inputs()
            matches = [i for i, name in inputs if name == expected_device]
            if len(matches) == 1 or len(inputs) == 1:
                selected = matches[0] if len(matches) == 1 else inputs[0][0]
                try:
                    reference = MidiInput(selected)
                    return reference.__enter__()
                except (OSError, RuntimeError, ValueError) as e:
                    message = str(e)
            elif inputs:
                message = "Multiple MIDI ports. Leave only the study keyboard connected."
            publish("study_waiting_midi", message=message)
            next_scan = f.timestamp_s + 1.
        _show(screen(f, message + "   B returns to live preview."))


def _baseline(cam, tracker, midi, original_keys, original_profile, take_index):
    from .trial import BASE_FRAMES, WHITE_SETTINGS, publish, screen, stable_baseline
    frames = deque(maxlen=BASE_FRAMES)
    clear_since, last_t, next_status = None, None, 0.
    reason = "Release all keys and lift the whole hand."
    while True:
        f = cam.read()
        hands, _ = tracker.observe(f.bgr, f.depth_mm, f.timestamp_s)
        incoming = midi.drain()
        gap = last_t is not None and f.timestamp_s-last_t > .35
        last_t = f.timestamp_s
        if any(e["kind"] == "MIDI_ERROR" for e in incoming):
            raise BackToPreview("MIDI input error during setup")
        if hands or incoming or gap:
            frames.clear()
            clear_since = None
        else:
            if clear_since is None:
                clear_since = f.timestamp_s
            frames.append(f)
        if f.timestamp_s >= next_status:
            publish("study_baseline", take=take_index, split=ROLES[take_index-1], message=reason)
            next_status = f.timestamp_s + 1.
        _show(screen(f, f"Take {take_index}/3   {reason}   {len(frames)}/{BASE_FRAMES}   B exits"))
        if len(frames) < BASE_FRAMES or f.timestamp_s-clear_since < 2.0:
            continue
        try:
            profile = calibrate_layout(f.bgr, f.depth_mm)
            if not same_measured_group(original_profile, profile):
                raise ValueError("Restore the same five white keys to view.")
            geom = load_keys(f.bgr, profile=profile)
            offsets = read_adjustments(WHITE_SETTINGS, geom, profile)
            keys = apply_adjustments(geom, offsets, profile)
            if len(keys) != 5 or len({k.lane for k in original_keys if k.key_type=="white"}) != 5:
                raise ValueError("Five measured white keys are required.")
            base = stable_baseline(frames, keys)
            return list(frames), profile, offsets, keys, base
        except ValueError as e:
            reason = str(e)
            frames.clear()
            clear_since = None


def _anchor(cam, midi, tracker, keys, baseline, take_index):
    from .trial import PitchAnchor, observe, publish
    anchor, dashboard, extractor = PitchAnchor(), Dashboard(), SurfaceExtractor(keys, baseline)
    next_status = 0.
    while anchor.result is None:
        f = cam.read()
        hands, mask, info = observe(f, tracker, extractor, keys)
        target = keys[0].note
        row = info[target]
        on_key = any(t.get("mapped_note") == target for h in hands for t in h["fingers"])
        moved = row["reliable"] and row["delta_mm"] > max(3., 3*(row["noise_mm"] or 0))
        events = midi.drain()
        if any(e["kind"] == "MIDI_ERROR" for e in events):
            raise BackToPreview("MIDI input error during pitch confirmation")
        anchor.update(events, bool(on_key or moved))
        message = ("Press the highlighted C for one second and release to START."
                   if anchor.message.startswith("Press and release") else anchor.message)
        if f.timestamp_s >= next_status:
            publish("study_waiting_anchor",take=take_index,split=ROLES[take_index-1],message=message)
            next_status = f.timestamp_s + 1.
        _show(dashboard.draw(f, keys, hands, mask, info, message,
                            f"Take {take_index}/3 | MIDI reference connected | B returns to preview", anchor=target))
    return anchor.result


def _record(cam, tracker, midi, keys, baseline, frames, manifest, folder, take):
    from .archive import BackgroundSessionWriter
    from .live import LiveDetection
    from .trial import observe, publish, step_at
    plan = manifest["plan"]
    engine = LiveDetection(keys)
    manifest["live_detector_mode"] = engine.mode
    extractor, dashboard = SurfaceExtractor(keys, baseline), Dashboard()
    phase_starts, pending = [], []
    first = last = None
    count = event_count = analyzed = downs = 0
    held = set()
    live_first = live_last = None
    tail = []
    completed = False
    next_status = 0.
    try:
        with BackgroundSessionWriter(folder, manifest) as writer:
            blank = np.zeros(frames[0].depth_mm.shape, dtype=bool)
            for frame in frames:
                writer.append(frame, [], blank, {}, "baseline")
            with (folder/"live_events.jsonl").open("x",encoding="utf-8",buffering=1) as log:
                while True:
                    f = cam.read()
                    last = f.timestamp_s
                    if first is None:
                        first = last
                    task = step_at(plan, last-first)
                    phase, left, cue = task if task else ("clear", 0, "Take complete. Lift your hand.")
                    if not phase_starts or phase != phase_starts[-1][1]:
                        phase_starts.append((last, phase))
                    hands, mask, features = observe(f, tracker, extractor, keys)
                    detected = engine.update(last, hands, features)
                    for e in detected:
                        log.write(json.dumps(e, allow_nan=False) + "\n")
                        event_count += 1
                    live_last = last
                    if live_first is None:
                        live_first = last
                    analyzed += 1
                    writer.append(f, hands, mask, features, phase)
                    count += 1
                    pending.extend(midi.drain())
                    if any(e["kind"] == "MIDI_ERROR" for e in pending):
                        for e in pending:
                            writer.add_midi(e)
                        raise BackToPreview("MIDI input interrupted. The partial take was saved.")
                    for e in pending:
                        if e["timestamp_s"] <= last:
                            writer.add_midi(e)
                            if e["channel"] == manifest["midi_anchor_channel"]:
                                if e["kind"] == "KEY_DOWN":
                                    held.add(e["note"])
                                    downs += 1
                                elif e["kind"] == "KEY_UP":
                                    held.discard(e["note"])
                    pending = [e for e in pending if e["timestamp_s"] > last]
                    if last >= next_status:
                        publish("study_recording", take=take, split=manifest["split"], directory=str(folder),
                                phase=phase, elapsed_s=round(last-first,1), frames=count)
                        next_status = last+1.
                    if task is None:
                        # The stored final frame defines the last labelled instant.
                        # Preserve any later callback separately for boundary diagnostics.
                        for e in pending + midi.drain():
                            if e["timestamp_s"] <= last:
                                writer.add_midi(e)
                            else:
                                tail.append(e)
                        completed = True
                        break
                    fps = (count-1)/(last-first) if last > first else 0.
                    _show(dashboard.draw(f, keys, hands, mask, features, cue,
                          f"Take {take}/3 | Saving {fps:.0f} fps | {left}s left in task | MIDI {downs} downs, {len(held)} held | B exits"))
    finally:
        if (folder/"manifest.json").exists():
            audit = audit_session(folder)
            coverage = midi_coverage(read_midi(folder), manifest["midi_anchor_channel"], manifest["keys"],
                phase_starts, last or 0., label_ok=completed and audit["midi"]["balanced_notes_in_capture"])
            summary = dict(completed=completed, split=manifest["split"], play_started_host_s=first,
                           last_host_s=last,play_frames=count,play_fps=audit["performance_fps"],audit=audit,
                           midi_coverage=coverage, phase_starts_host_s=phase_starts,
                           live_event_count=event_count, live_detector=engine.mode, live_frame_count=analyzed,
                           live_first_host_s=live_first, live_last_host_s=live_last,
                           live_events_complete=completed and analyzed==audit["performance_frames"],
                           midi_after_final_frame=tail)
            _save(folder/"summary.json", summary)
    return summary


def run_live_study(cam, tracker, original_keys, profile, reference_session=None, *,
                   output=ROOT/"sessions", environment=None):
    """A camera-owner calls this from its existing live window. No camera reopen."""
    from .trial import key_manifest, publish
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    plans = load_protocol()
    prior = {}
    if reference_session is not None:
        path = Path(reference_session)/"manifest.json"
        if path.is_file():
            prior = json.loads(path.read_text(encoding="utf-8"))
    study_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    report_path = output/f"study-{study_id}.json"
    report = {"study_id":study_id, "completed":False, "planned_splits":list(ROLES), "sessions":[],
              "plan_seconds":[sum(s[1] for s in plans[r]) for r in ROLES],
              "environment":environment or "not_reported", "coverage":[], "report":str(report_path)}
    _save(report_path, report)
    midi = None
    try:
        midi = _select_midi(cam, prior.get("input_device"))
        for take, role in enumerate(ROLES,1):
            if shutil.disk_usage(output).free < 1.6*1024**3:
                raise BackToPreview("Insufficient disk space for the next lossless take")
            frames, setup, offsets, relative, base = _baseline(cam,tracker,midi,original_keys,profile,take)
            with HandTracker(registration=setup["registration"]) as local:
                local.set_reference(base.median_mm)
                channel, pitch = _anchor(cam,midi,local,relative,base,take)
                if take > 1 and (pitch,channel) != (report["anchor_midi"], report["midi_anchor_channel"]):
                    raise BackToPreview("MIDI anchor changed during the study. Check the octave and transpose settings.")
                report["anchor_midi"],report["midi_anchor_channel"]=pitch,channel
                keys = apply_adjustments(load_keys(frames[-1].bgr,anchor_midi=pitch,profile=setup),offsets,setup)
                local.set_reference(base.median_mm)
                session_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                folder = output/session_id
                manifest = dict(session_id=session_id,source_session_id=session_id,study_id=study_id,
                    study_take=take,split=role,source=cam.description.get("source","astra_pro_hardware"),
                    plan=plans[role], phase_cues_are_labels=False, os=platform.platform(),camera=cam.description,
                    midi_anchor_channel=channel,anchor_midi=pitch,pitch_verified=True,input_device=midi.name,
                    midi_start_bracket_s=midi.start_bracket_s,environment=report["environment"],
                    setup_profile=setup, keys=key_manifest(keys), baseline_frames=len(frames),
                    white_adjustments=offsets, geometry_scope="five_white_keys")
                report["sessions"].append(str(folder))
                _save(report_path, report)
                result = _record(cam,local,midi,keys,base,frames,manifest,folder,take)
                report["coverage"].append(result["midi_coverage"])
                _save(report_path, report)
        report["completed"] = True
    except BackToPreview as e:
        report["reason"] = str(e)
    finally:
        if midi is not None:
            midi.close()
        _save(report_path, report)
        publish("study_complete" if report["completed"] else "study_interrupted",
                report=str(report_path),sessions=report["sessions"],reason=report.get("reason"))
    return report
