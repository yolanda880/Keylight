"""Live depth preview and MIDI-labelled performances over the measured white keys."""
import argparse
from collections import Counter, deque
from datetime import datetime, timezone
import hashlib
import json
from math import ceil
from pathlib import Path
import shutil

import cv2
import numpy as np

from .acquisition import Camera, MidiInput, list_inputs
from .archive import BackgroundSessionWriter, audit_session, read_midi
from .hands import HandTracker
from .live import LiveDetection
from .live_anchor import restore_pitch
from .preview import depth_image
from .study import ROLES, midi_coverage
from .surfaces import Baseline, SurfaceExtractor, calibrate_layout
from .trial import BASE_FRAMES, PitchAnchor, key_manifest, observe
from .white_layout import same_measured_group


ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "outputs/local/wide"
WINDOW = "NoteFall | Visible white keys"


def describe_detector(path):
    path = Path(path) if path else ROOT/"configs/live_detection.json"
    raw = path.read_bytes()
    config = json.loads(raw)
    details = dict(mode=config["mode"], config=config, config_sha256=hashlib.sha256(raw).hexdigest())
    if config["mode"] in ("forest","neighbor_forest"):
        model=(ROOT/config["forest_model"]).read_bytes()
        header=json.loads(model)
        details.update(model_sha256=hashlib.sha256(model).hexdigest(),
                       variant=header["variant"] if config["mode"]=="forest" else header["format"])
    if config["mode"]=="context_rule":
        files=["mlpiano/wide_candidate.py","mlpiano/fast_rules.py","configs/fast_rule.json"]
        details["source_sha256"]={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files}
    return details


class ReturnToPreview(Exception):
    pass


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    try:
        pending.replace(path)
    except PermissionError:
        if path.name != "status.json":
            raise


def consume(name):
    try:
        (LIVE / (name + ".request")).unlink()
    except FileNotFoundError:
        return False
    return True


def status(state, **data):
    save(LIVE / "status.json", dict(state=state, **data))


def poll_key():
    key = cv2.waitKey(1) & 255
    if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
        raise KeyboardInterrupt
    return chr(key).lower() if key < 128 else ""


def small_text(canvas, text, position, *, color=(230,238,241), scale=.56):
    cv2.putText(canvas, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def screen(frame, keys, hands, states, cue, footer, target=None, *, unavailable=()):
    """Keep the entire keyboard width; show the actual target and observed held keys separately."""
    rgb = frame.bgr.copy()
    depth = depth_image(frame.depth_mm)
    colors = {"IDLE": (185,195,195), "PRESSED": (70,245,95), "HELD": (70,245,95),
              "UNKNOWN": (105,110,119)}
    targets = {target} if isinstance(target,str) else set(target or ())
    for key in keys:
        polygon = np.rint(key.rgb_polygon).astype(np.int32)
        colour = colors.get(states.get(key.note), colors["IDLE"])
        if key.note in targets:
            fill = rgb.copy()
            cv2.fillPoly(fill, [polygon], (0,223,255))
            cv2.addWeighted(fill, .55, rgb, .45, 0, dst=rgb)
            colour = (0,235,255)
        cv2.polylines(rgb, [polygon], True, colour, 2 if key.note in targets else 1, cv2.LINE_AA)
        cv2.polylines(depth, [np.rint(key.depth_polygon).astype(np.int32)], True, colour, 1)
        x, y = np.mean(polygon[:2], axis=0).astype(int)
        cb = (min(max(0, x-8), rgb.shape[1]-23), max(14, y-3))
        cv2.putText(rgb, key.note, cb, 0, .30, (12,15,22), 2, cv2.LINE_AA)
        small_text(rgb, key.note, cb, color=colour, scale=.30)
    amber = (45, 177, 255)
    outlines = [k.rgb_polygon for k in keys] + [k.depth_polygon for k in keys]
    for row in unavailable:
        for canvas, field in ((rgb, 'rgb_polygon'), (depth, 'depth_polygon')):
            polygon = np.rint(row[field]).astype(np.int32)
            if cv2.contourArea(polygon) < 1:
                continue
            outlines.append(polygon)
            cv2.polylines(canvas, [polygon], True, amber, 1, cv2.LINE_AA)
            x, y = np.mean(polygon[:2], axis=0).astype(int)
            text = row['note'] + '*'
            w = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .30, 1)[0][0]
            pos = (min(max(0, x-w//2), canvas.shape[1]-w-1), max(14, y-3))
            cv2.putText(canvas, text, pos, 0, .30, (12,15,22), 2, cv2.LINE_AA)
            small_text(canvas, text, pos, color=amber, scale=.30)
    for hand in hands:
        for finger in hand["fingers"]:
            cv2.circle(rgb, tuple(np.rint(finger["rgb_xy"]).astype(int)), 3, (244,128,255), -1)
    if outlines:
        outlines = np.concatenate(outlines)
        y0 = max(0, int(outlines[:,1].min()) - 34)
        y1 = min(rgb.shape[0], int(outlines[:,1].max()) + 36)
    else:
        y0, y1 = 0, rgb.shape[0]
    images = [cv2.resize(a[y0:y1], (1040,270), interpolation=cv2.INTER_LINEAR) for a in (rgb,depth)]
    panel = np.full((642,1040,3), (31,28,26), np.uint8)
    small_text(panel, cue, (15,32), scale=.72)
    panel[50:320] = images[0]
    panel[336:606] = images[1]
    if unavailable:
        footer += "   |   * Weak depth: display only"
    small_text(panel, footer, (15,632))
    return panel


def reference_for(profile):
    paths = [p for p in (LIVE/"pitch-anchor.json", ROOT/"outputs/local/trial/pitch-anchor.json") if p.exists()]
    if paths:
        path = max(paths, key=lambda p: p.stat().st_mtime_ns)
        if restore_pitch(profile, path) is not None:
            return json.loads(path.read_text(encoding="utf-8"))
    return None


def open_midi(reference):
    ports = list_inputs()
    expected = (reference or {}).get("input_device")
    matches = [i for i, name in ports if name == expected]
    if len(matches) == 1:
        return MidiInput(matches[0])
    if len(ports) == 1 and expected is None:
        return MidiInput(ports[0][0])
    raise ReturnToPreview("Connect the same USB keyboard to collect independent note labels.")


def initial_profile(cam):
    while True:
        frame = cam.read()
        try:
            if callable(getattr(type(cam), "locate_profile", None)):
                return cam.locate_profile(frame)
            return calibrate_layout(frame.bgr, frame.depth_mm)
        except ValueError as err:
            msg = str(err)
        status("locating", message=msg)
        cv2.imshow(WINDOW, screen(frame, [], [], {}, "Clear the keys for measurement.", msg))
        poll_key()


def measured_keys(frames, profile, ref, base, rgb, depth, *, progress=None):
    from .wide_layout import locate_visible_keys
    kwargs = {"progress": progress} if progress is not None else {}
    keys, evidence = locate_visible_keys(rgb, depth, profile, ref["anchor_midi"] if ref else None, **kwargs)
    extractor = SurfaceExtractor(keys,base)
    blank = np.zeros(depth.shape,bool)
    rows = [extractor.measure(f.depth_mm, blank) for f in frames]
    required = max(3, ceil(.80 * len(rows)))
    coverage = {}
    for key in keys:
        signals = [r[key.note] for r in rows]
        coverage[key.note] = dict(lane=key.lane,
            usable_frames=sum(bool(s["reliable"] and abs(s["delta_mm"]) <= max(4.,3*(s["noise_mm"] or 0.)))
                              for s in signals),
            min_visible_fraction=min(float(s["visible_fraction"]) for s in signals))
    excluded = [k.note for k in keys if coverage[k.note]["usable_frames"] < required]
    unavailable = [dict(lane=row['lane'], rgb_polygon=row['rgb_polygon'], depth_polygon=row['depth_polygon'],
                        reason=row['reason'], boundary_source=row['boundary_source'])
                   for row in evidence.get('omitted', ()) if 'depth_polygon' in row and not row['partial']]
    measurements = {row['lane']: row for row in evidence.get('keys', ())}
    for k in keys:
        if k.note in excluded and not measurements.get(k.lane, {}).get('partial', False):
            unavailable.append(dict(lane=k.lane, rgb_polygon=k.rgb_polygon.tolist(), depth_polygon=k.depth_polygon.tolist(),
                                    reason="Unstable resting depth", boundary_source=measurements.get(k.lane, {}).get('boundary_source', 'white_seams')))
    keys = [k for k in keys if k.note not in excluded]
    if not any(k.lane == profile["anchor_lane"] for k in keys):
        raise ValueError("Insufficient resting surface coverage on the pitch anchor. Clear the keys.")
    return keys,dict(evidence, baseline_by_note=coverage, baseline_excluded=excluded,
                     unavailable_key_outlines=unavailable,
                     baseline_frames=len(rows), required_reliable_frames=required,
                     exclusion_reason="Requires stable depth in at least two regions in 80% of resting frames.")


def rest_images(frames, base):
    rgb = np.median(np.stack([f.bgr for f in frames]),axis=0).astype(np.uint8)
    depth = np.where(base.valid_fraction >= .5, np.nan_to_num(base.median_mm), 0).astype(np.uint16)
    return rgb, depth


def setup(cam, tracker, profile, *, midi=None, role=None):
    frames = deque(maxlen=BASE_FRAMES)
    message = "Lift both hands. Measuring the resting white keys."
    last_status = 0.
    while True:
        frame = cam.read()
        hands, _ = tracker.observe(frame.bgr, frame.depth_mm, frame.timestamp_s)
        incoming = midi.drain() if midi is not None else []
        if any(e["kind"] == "MIDI_ERROR" for e in incoming):
            raise ReturnToPreview("MIDI input interrupted during baseline.")
        if hands or incoming or (frames and frame.timestamp_s-frames[-1].timestamp_s > .35):
            frames.clear()
        else:
            frames.append(frame)
        if callable(getattr(type(cam), "baseline_progress", None)):
            cam.baseline_progress(len(frames), BASE_FRAMES, hands)
        if frame.timestamp_s >= last_status:
            cv2.imshow(WINDOW, screen(frame, [], hands, {}, message, f"Empty frames  {len(frames)} / {BASE_FRAMES}"))
            status("baseline", split=role, message=message, frames=len(frames), detected_hands=len(hands))
            last_status = frame.timestamp_s + .25
        command = poll_key()
        if command == "r":
            raise ReturnToPreview("Measuring the new keyboard pose.")
        if command == "b" and role:
            raise ReturnToPreview("Take cancelled before recording.")
        if len(frames) != BASE_FRAMES:
            continue
        try:
            if callable(getattr(type(cam), "calibration_step", None)):
                cam.calibration_step("baseline")
            base = Baseline.from_frames([f.depth_mm for f in frames])
            rgb, depth = rest_images(frames, base)
            fresh = calibrate_layout(rgb, depth)
            if not same_measured_group(profile, fresh):
                raise ValueError("Keyboard view changed. Press R to measure the new view.")
            reference = reference_for(fresh)
            progress = cam.calibration_step if callable(getattr(type(cam), "calibration_step", None)) else None
            keys, evidence = measured_keys(frames,fresh,reference,base,rgb,depth, progress=progress)
            tracker.set_reference(base.median_mm)
            return list(frames), fresh, reference, keys, evidence, base
        except ValueError as err:
            message = str(err)
            frames.clear()
            if message.startswith("Keyboard view changed"):
                raise ReturnToPreview(message)


def verify_pitch(cam, tracker, midi, keys, profile, base):
    anchor = PitchAnchor()
    target = next(k.note for k in keys if k.lane == profile["anchor_lane"])
    extractor = SurfaceExtractor(keys, base)
    while anchor.result is None:
        f = cam.read()
        hands, _, features = observe(f, tracker, extractor, keys)
        signal = features[target]
        down = signal["reliable"] and signal["delta_mm"] > max(3., 3*(signal["noise_mm"] or 0.))
        events = midi.drain()
        if any(e["kind"] == "MIDI_ERROR" for e in events):
            raise ReturnToPreview("MIDI input interrupted during note confirmation.")
        anchor.update(events, down)
        msg = f"Press the highlighted {target} for one second, then release."
        status("pitch_anchor", target=target, input_device=midi.name, message=anchor.message)
        cv2.imshow(WINDOW, screen(f, keys, hands, {}, msg, anchor.message, target))
        if poll_key() == "b" or consume("cancel"):
            raise ReturnToPreview("Pitch confirmation cancelled.")
    channel, pitch = anchor.result
    ref = dict(pitch_verified=True, setup_profile=profile, anchor_midi=pitch, midi_anchor_channel=channel,
               input_device=midi.name, captured_at=datetime.now(timezone.utc).isoformat(),
               reference="Independent MIDI C down/up and measured displacement of highlighted seed lane")
    save(LIVE/"pitch-anchor.json", ref)
    return ref


class Performance:
    """Advance the displayed target only on a complete independently observed physical contact."""
    cue_delay = 3.
    def __init__(self, keys, role, channel, passes=2):
        pitches = [k.midi for k in keys]
        if role not in ROLES or None in pitches or not pitches or passes < 1:
            raise ValueError("A labelled visible-key performance requires a split and verified pitches.")
        pitches.sort()
        self.names = {k.midi: k.note for k in keys}
        if role == "validation":
            pitches.reverse()
        if role == "test":
            pitches = [p for i in range(0,len(pitches),2) for p in reversed(pitches[i:i+2])]
        self.order = []
        for i in range(passes):
            self.order.extend(reversed(pitches) if i % 2 else pitches)
        self.channel = channel
        self.start = self.end = self.target_since = None
        self.index = 0
        self.held = {}
        self.overlapped = set()
        self.counts = Counter()

    @property
    def target_pitches(self):
        return (self.order[self.index],) if self.index < len(self.order) else ()

    @property
    def target(self):
        return " + ".join(self.names[p] for p in self.target_pitches) or None

    def accepts(self, pitch, start, end, isolated):
        return self.target_pitches == (pitch,)

    def phase(self, stamp):
        if self.start is None or stamp < self.start+3.:
            return "rest"
        return "scale" if self.index < len(self.order) else "clear"

    def update(self, stamp, events):
        if self.start is None:
            self.start = stamp
            self.target_since = stamp + self.cue_delay
        for event in events:
            if event["kind"] == "MIDI_ERROR":
                raise ReturnToPreview("WinMM reported an input error. Partial take saved.")
            if event.get("channel") != self.channel:
                continue
            p, t = event["note"], event["timestamp_s"]
            if event["kind"] == "KEY_DOWN":
                if self.held and p not in self.held:
                    self.overlapped.update(self.held)
                    self.overlapped.add(p)
                self.held.setdefault(p,t)
            elif event["kind"] == "KEY_UP":
                first = self.held.pop(p,None)
                isolated = p not in self.overlapped
                self.overlapped.discard(p)
                if first is None:
                    continue
                self.counts[p] += 1
                if self.index < len(self.order) and first >= self.target_since and self.accepts(p,first,t,isolated):
                    self.index += 1
                    self.target_since = t
                    if self.index == len(self.order):
                        self.end = t
        return self.end is not None and stamp >= self.end + 3. and not self.held

    def cue(self, phase):
        if phase == "rest":
            return "Rest several fingers on the keys. Keep every key up."
        if phase == "clear":
            return "Release the keys and lift your hands."
        return f"{self.index+1}/{len(self.order)}   Press {self.target}, hold briefly, then release."


class FocusPerformance(Performance):
    """Check overlapping independent MIDI contact intervals in a fixed classroom exercise."""
    cue_delay = 6.
    min_overlap = .12
    max_onset_gap = .18

    def __init__(self, keys, role, channel, *, challenge=False):
        super().__init__(keys,role,channel,1)
        # Physical F4/G4, E4/F4 and D2/E2 plus unflagged central/high controls.
        tasks=[(65,), (67,), (65,67), (64,), (65,), (64,65), (38,), (40,),
               (38,40), (57,), (60,), (72,), (65,67), (64,65), (38,40), (62,)]
        missing=sorted({p for chord in tasks for p in chord} - self.names.keys())
        if missing:
            raise ValueError(f"Focus protocol needs visible MIDI pitches {missing}. Restore the full keyboard view.")
        if role=="validation":
            tasks=list(reversed(tasks))
        if role=="test":
            tasks=tasks[1::2]+tasks[::2]
        self.sweep_size=0
        if challenge:
            if role!="test":
                raise ValueError("The independent challenge must be assigned to test before recording.")
            sweep=[(p,) for p in sorted(self.names,reverse=True)]
            self.sweep_size=len(sweep)
            tasks=sweep+[(65,), (65,67), (64,65), (40,), (38,40),
                         (38,), (38,40), (67,), (65,67), (60,62)]
        self.order=tasks
        self.intervals={}
        self.accepted=[]

    @property
    def target_pitches(self):
        return self.order[self.index] if self.index < len(self.order) else ()

    def accepts(self, pitch, start, end, isolated):
        target=self.target_pitches
        if pitch not in target or (len(target)==1 and not isolated):
            return False
        self.intervals[pitch]=(start,end)
        if not all(p in self.intervals for p in target):
            return False
        starts,ends=zip(*(self.intervals[p] for p in target))
        overlap=min(ends)-max(starts)
        onset_gap=max(starts)-min(starts)
        if len(target)>1 and (overlap < self.min_overlap or onset_gap > self.max_onset_gap):
            return False
        self.accepted.append(dict(step=self.index+1,pitches=list(target),
            intervals=[list(self.intervals[p]) for p in target], overlap_s=overlap, onset_gap_s=onset_gap))
        self.intervals.clear()
        return True

    def phase(self, stamp):
        if self.start is None or stamp < self.start+3.:
            return "rest"
        if stamp < self.start+self.cue_delay:
            return "touch"
        if not self.target_pitches:
            return "clear"
        if self.index < self.sweep_size:
            return "scale"
        return "chord" if len(self.target_pitches)==2 else "single"

    def cue(self, phase):
        if phase=="touch":
            return "Brush your fingertips lightly across the whites. Keep every key up."
        if phase=="chord":
            return f"{self.index+1}/{len(self.order)}   Press {self.target} together, hold half a second, release both."
        return super().cue(phase)


def record(cam, tracker, midi, data, role, folder, passes=2, detector_config=None, *, focus=False, challenge=False):
    frames, profile, reference, keys, evidence, base = data
    engine = LiveDetection(keys, detector_config) if detector_config else LiveDetection(keys)
    channel = reference["midi_anchor_channel"]
    directed = focus or challenge
    guide = FocusPerformance(keys,role,channel,challenge=challenge) if directed else Performance(keys,role,channel,passes)
    protocol = "visible_challenge_v1" if challenge else "focus_adjacent_v1" if focus else "visible_scale_v1"
    source = cam.description.get("source", "astra_pro_hardware" if isinstance(cam, Camera) else "offline")
    manifest = dict(session_id=folder.name, source_session_id=folder.name, split=role, source=source,
                    camera=cam.description, pitch_verified=True, input_device=midi.name, anchor_midi=reference["anchor_midi"],
                    midi_anchor_channel=guide.channel, midi_start_bracket_s=midi.start_bracket_s,
                    environment="not_reported", setup_profile=profile, wide_layout=evidence, keys=key_manifest(keys),
                    geometry_scope="visible_white_keys", baseline_frames=len(frames), phase_cues_are_labels=False,
                    reference=reference, live_detector_mode=engine.mode, live_detector_settings=describe_detector(detector_config),
                    protocol=protocol, prompted_pitches=guide.order)
    if directed:
        manifest.update(chord_min_overlap_s=guide.min_overlap,chord_max_onset_gap_s=guide.max_onset_gap)
    ext = SurfaceExtractor(keys,base)
    phases, queued, tail, before = [], [], [], []
    first = last = None
    next_render = next_status = next_disk = 0.
    count = live_count = 0
    done = False
    interrupted = None
    try:
        with BackgroundSessionWriter(folder,manifest) as writer:
            blank = np.zeros(frames[0].depth_mm.shape,bool)
            for f in frames:
                writer.append(f, [], blank, {}, "baseline")
            with (folder/"live_events.jsonl").open("x",encoding="utf-8",buffering=1) as log:
                while not done:
                    f = cam.read()
                    last = f.timestamp_s
                    if first is None:
                        first = last
                    phase = guide.phase(last)
                    if not phases or phase != phases[-1][1]:
                        phases.append((last,phase))
                    hands, mask, feat = observe(f,tracker,ext,keys)
                    edges = engine.update(last,hands,feat)
                    for edge in edges:
                        log.write(json.dumps(edge,allow_nan=False)+"\n")
                    live_count += len(edges)
                    count += 1
                    writer.append(f,hands,mask,feat,phase)
                    queued.extend(midi.drain())
                    before.extend(e for e in queued if e["timestamp_s"] < first)
                    ready = [e for e in queued if first <= e["timestamp_s"] <= last]
                    queued = [e for e in queued if e["timestamp_s"] > last]
                    for e in ready:
                        writer.add_midi(e)
                    done = guide.update(last,ready)
                    if last >= next_render:
                        current_phase = guide.phase(last)
                        text = guide.cue(current_phase)
                        footer = f"{role.title()}  |  {len(guide.names)} white keys  |  Independent MIDI reference  |  B ends take"
                        target = None if current_phase in ("rest","touch","clear") else [guide.names[p] for p in guide.target_pitches]
                        cv2.imshow(WINDOW,screen(f,keys,hands,engine.states,text,footer,target))
                        next_render = last+.06
                    if last >= next_status:
                        status("recording", split=role, protocol=protocol, directory=str(folder), phase=guide.phase(last),
                               target=guide.target, step=guide.index, total_steps=len(guide.order),
                               expected=guide.cue(guide.phase(last)), paired_midi_by_note={guide.names[p]:n for p,n in
                                   guide.counts.items() if p in guide.names}, camera_presses=engine.press_count, frames=count)
                        next_status = last+.4
                    if last >= next_disk:
                        if shutil.disk_usage(folder).free < 350*1024**2:
                            raise ReturnToPreview("Free disk space is too low. Partial take saved.")
                        next_disk = last+3.
                    if poll_key()=="b" or consume("cancel") or last-guide.target_since>60.:
                        raise ReturnToPreview("Take stopped before all targets were completed.")
                tail = queued + midi.drain()
                for e in tail:
                    if first <= e["timestamp_s"] <= last:
                        writer.add_midi(e)
                    elif e["timestamp_s"] < first:
                        before.append(e)
                tail = [e for e in tail if e["timestamp_s"] > last]
    except ReturnToPreview as exc:
        interrupted = str(exc)
    finally:
        if (folder/"manifest.json").is_file():
            audit = audit_session(folder)
            covered = midi_coverage(read_midi(folder),guide.channel,manifest["keys"],phases,last or 0.,
                                    label_ok=done and audit["midi"]["balanced_notes_in_capture"])
            required = {guide.names[p] for chord in guide.order for p in chord} if directed else set(guide.names.values())
            missing = sorted(required.intersection(covered["missing_pitches"]))
            completed = bool(done and audit["midi"]["balanced_notes_in_capture"] and not missing)
            summary = dict(completed=completed,split=role,protocol=protocol,required_notes=sorted(required),
                           missing_required_notes=missing,reason=interrupted,play_started_host_s=first,last_host_s=last,
                           play_frames=count,play_fps=audit["performance_fps"],audit=audit,phase_starts_host_s=phases,
                           midi_coverage=covered,live_event_count=live_count,live_detector=engine.mode,live_frame_count=count,
                           live_first_host_s=first,live_last_host_s=last,live_events_complete=done and
                           count==audit["performance_frames"],midi_after_final_frame=tail,midi_before_first_frame=before)
            if directed:
                summary["verified_targets"]=guide.accepted
            save(folder/"summary.json",summary)
            suffix="challenge" if challenge else ("focus-" if focus else "")+role
            save(LIVE/("latest-"+suffix+".json"),dict(directory=str(folder),**summary))
    if not completed:
        raise ReturnToPreview(interrupted or "Incomplete MIDI contact reference. The partial take was saved.")
    return summary


def monitor(cam, initial_role=None, all_roles=False, passes=2, detector_config=None, *, focus_default=False):
    profile = initial_profile(cam)
    queued = list(ROLES) if all_roles else ([initial_role] if initial_role else [])
    with HandTracker(registration=profile["registration"]) as tracker:
        data = setup(cam,tracker,profile)
        frames, profile, ref, keys, evidence, base = data
        last_result = None
        message = ""
        next_status = next_render = 0.
        recent = deque(maxlen=20)
        extractor = SurfaceExtractor(keys,base)
        engine = LiveDetection(keys,detector_config) if detector_config else LiveDetection(keys)
        descriptor = describe_detector(detector_config)
        save(LIVE/"layout.json",dict(seed_profile=profile,keys=key_manifest(keys),evidence=evidence,
                                    pitch_verified=ref is not None))
        while True:
            f = cam.read()
            hands, _, feat = observe(f,tracker,extractor,keys)
            recent.extend(engine.update(f.timestamp_s,hands,feat))
            if f.timestamp_s >= next_render:
                excluded = evidence.get("baseline_excluded",[])
                scope = f"{len(keys)} white keys" + (f"  |  Weak depth: {', '.join(excluded)}" if excluded else "")
                footer = scope + "  |  T train   V validation   X test   A confirm pitch   R realign"
                cv2.imshow(WINDOW,screen(f,keys,hands,engine.states,message or engine.message(f.timestamp_s),footer))
                next_render=f.timestamp_s+.06
            if f.timestamp_s >= next_status:
                status("live_preview",pitch_verified=ref is not None, key_count=len(keys),
                       notes=[k.note for k in keys],reliable_notes=[n for n,r in feat.items() if r["reliable"]],
                       depth_frame_index=f.metadata.get("depth_frame_index"),detected_hands=len(hands),
                       current_states=engine.states,recent_events=list(recent),detector=engine.mode,
                       detector_settings=descriptor,
                       message=message,last_session=last_result)
                next_status=f.timestamp_s+.5
            cmd = poll_key()
            if cmd=="r" or consume("realign"):
                return
            if consume("reload"):
                try:
                    new_config=LIVE/"selected-detector.json"
                    if not new_config.is_file():
                        new_config=ROOT/"configs/visible_live.json"
                    settings=describe_detector(new_config)
                    engine=LiveDetection(keys,new_config)
                    detector_config=new_config
                    descriptor=settings
                    recent.clear()
                    message=f"Loaded {engine.mode} detector."
                except (ValueError,OSError,KeyError) as exc:
                    message=f"Could not load selected detector: {exc}"
                continue
            if consume("study"):
                queued=list(ROLES)
            focus = focus_default
            role = queued.pop(0) if queued else next((r for r,k in zip(ROLES,"tvx") if cmd==k or consume(r)),None)
            challenge = role is None and consume("challenge")
            if challenge:
                role = "test"
            if role is None:
                role = next((r for r in ROLES if consume("focus-"+r)),None)
                if role is not None:
                    focus = True
            if not role and cmd!="a" and not consume("anchor"):
                continue
            try:
                with open_midi(ref) as midi:
                    data=setup(cam,tracker,profile,midi=midi,role=role or "anchor")
                    frames, profile, ref, keys, evidence, base = data
                    if ref is None or cmd=="a" or role is None:
                        ref = verify_pitch(cam,tracker,midi,keys,profile,base)
                        keys,evidence = measured_keys(frames,profile,ref,base,*rest_images(frames,base))
                    data=frames,profile,ref,keys,evidence,base
                    save(LIVE/"layout.json",dict(seed_profile=profile,keys=key_manifest(keys),evidence=evidence,pitch_verified=True))
                    if role:
                        scope_path=LIVE/"training-scope.json"
                        if (role!="train" or focus) and scope_path.exists():
                            trained=json.loads(scope_path.read_text(encoding="utf-8"))
                            if sorted(trained["notes"])!=sorted(k.note for k in keys):
                                raise ReturnToPreview("The measured key set differs from the training take. Check the framing.")
                        folder=ROOT/"sessions"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                        record(cam,tracker,midi,data,role,folder,passes,detector_config,focus=focus,challenge=challenge)
                        if role=="train" and not focus:
                            save(scope_path,dict(session=folder.name,notes=[k.note for k in keys],profile=profile))
                        last_result=dict(directory=str(folder),split=role,focus=focus,challenge=challenge)
                        message=f"Saved {role} performance."
                    else:
                        message="Physical pitch confirmed."
            except (ReturnToPreview,ValueError,OSError,RuntimeError) as err:
                queued.clear()
                message=str(err)
            tracker.set_reference(base.median_mm)
            extractor=SurfaceExtractor(keys,base)
            engine=LiveDetection(keys,detector_config) if detector_config else LiveDetection(keys)
            recent.clear()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    start=parser.add_mutually_exclusive_group()
    start.add_argument("--study",action="store_true",help="Collect separate train, validation and test performances")
    start.add_argument("--take",choices=ROLES)
    parser.add_argument("--passes",type=int,default=2)
    parser.add_argument("--detector-config",type=Path)
    parser.add_argument("--focus",action="store_true",help="Use 16 targeted single/chord prompts per take")
    args=parser.parse_args()
    if args.passes<1:
        parser.error("Passes must be positive")
    LIVE.mkdir(parents=True,exist_ok=True)
    if args.detector_config is None and (ROOT/"configs/visible_live.json").is_file():
        args.detector_config=ROOT/"configs/visible_live.json"
    cv2.namedWindow(WINDOW,cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW,1040,642)
    try:
        with Camera() as cam:
            role,all_roles=args.take,args.study
            while True:
                try:
                    monitor(cam,role,all_roles,args.passes,args.detector_config,focus_default=args.focus)
                except ReturnToPreview as exc:
                    status("locating",message=str(exc))
                role,all_roles=None,False
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        status("closed")


if __name__=="__main__":
    main()
