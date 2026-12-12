"""Five-finger feasibility acquisition, with independent MIDI contact labels."""
import argparse
from collections import deque
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
import platform
import shutil
import time

import cv2
import numpy as np
try:
    from openni.utils import InitializationError, OpenNIError
except ModuleNotFoundError:  # Offline geometry and replay do not need the camera SDK.
    InitializationError = OpenNIError = RuntimeError

from .acquisition import Camera, MidiInput, list_inputs
from .archive import SessionWriter, audit_session
from .display import Dashboard
from .fusion import associate
from .hands import HandTracker
from .live import LiveDetection
from .preview import depth_image
from .surfaces import Baseline, SurfaceExtractor, calibrate_layout, load_keys
from .white_layout import same_measured_group


ROOT = Path(__file__).resolve().parents[1]
WINDOW = "NoteFall | Five-finger depth experiment"
BASE_FRAMES = 24
LIVE = ROOT/"outputs/local/trial"
WHITE_SETTINGS = ROOT/"configs/user_white_keys.json"
CAMERA_ERRORS = (OSError,RuntimeError,InitializationError,OpenNIError)


def publish(state, **data):
    LIVE.mkdir(parents=True,exist_ok=True)
    tmp=LIVE/"status.tmp"
    tmp.write_text(json.dumps(dict(state=state,**data)),encoding="utf-8")
    try:
        tmp.replace(LIVE/"status.json")
    except PermissionError:
        # Windows readers can briefly hold the status file. The next update
        # supersedes this sample; recording frames and MIDI must continue.
        pass


def read_plan(path):
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if not plan or any(len(step) != 3 or step[1] <= 0 for step in plan):
        raise ValueError("Expected a nonempty list of [task, seconds, instruction]")
    return plan


def step_at(plan, elapsed):
    for name, seconds, cue in plan:
        if elapsed < seconds:
            return name, int(np.ceil(seconds-elapsed)), cue
        elapsed -= seconds
    return None


def key_manifest(keys):
    return [dict(note=k.note, midi=k.midi, lane=k.lane, key_type=k.key_type, pitch_source=k.pitch_source,
                 rgb_polygon=k.rgb_polygon.tolist(), depth_polygon=k.depth_polygon.tolist(),
                 regions={name: poly.tolist() for name,poly in k.regions.items()}) for k in keys]


class PitchAnchor:
    """Require one paired white-note contact and independent evidence on the marked lane."""
    def __init__(self):
        self.down = None
        self.seen_on_lane = False
        self.result = None
        self.message = "Press and release the cyan white key with one finger."

    def update(self, events, on_lane):
        for event in events:
            if event["kind"] == "MIDI_ERROR":
                self.down = None
                self.message = "MIDI input error. Release all notes and retry."
                continue
            pair = (event["channel"],event["note"])
            if event["kind"] == "KEY_DOWN":
                if self.down is not None or event["note"] % 12 != 0:
                    self.down = None
                    self.message = "Expected the C beside a pair of black keys. Check the cyan outline and transpose setting."
                    continue
                self.down, self.seen_on_lane = pair, on_lane
            elif self.down == pair and event["kind"] == "KEY_UP":
                if self.seen_on_lane or on_lane:
                    self.result = pair
                else:
                    self.message = "MIDI received, highlighted lane unconfirmed. Hold it briefly and retry."
                self.down = None
        if self.down is not None:
            self.seen_on_lane |= on_lane
        return self.result


def show(image):
    cv2.imshow(WINDOW,image)
    key = cv2.waitKey(1) & 255
    if key in (27,ord("q")) or cv2.getWindowProperty(WINDOW,cv2.WND_PROP_VISIBLE) < 1:
        raise KeyboardInterrupt
    return key


def screen(frame, message):
    image = cv2.hconcat([frame.bgr, depth_image(frame.depth_mm)])
    bar = np.full((56,image.shape[1],3),24,np.uint8)
    cv2.putText(bar,message,(14,34),cv2.FONT_HERSHEY_SIMPLEX,.60,(240,240,240),1,cv2.LINE_AA)
    return cv2.vconcat([image,bar])


def requested(name):
    path=LIVE/(name+".request")
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True


def alignment_snapshot(frame, image):
    if requested("alignment-snapshot"):
        tmp=LIVE/"alignment-frame.tmp.npz"
        np.savez_compressed(tmp, bgr=frame.bgr, depth_mm=frame.depth_mm,
                            timestamp_s=frame.timestamp_s, depth_frame_index=frame.metadata["depth_frame_index"])
        tmp.replace(LIVE/"alignment-frame.npz")
        jpg=LIVE/"alignment-view.tmp.jpg"
        cv2.imencode(".jpg",image)[1].tofile(jpg)
        jpg.replace(LIVE/"alignment-view.jpg")


def position_camera(cam):
    """Show both full sensor images, without measuring the moving instrument."""
    requested("align-ready")
    next_status=0.
    while True:
        f=cam.read()
        message="Position the keyboard. Keep the white fronts at the top, then clear the keys. Enter when ready."
        view=screen(f,message)
        for x,title in ((12,"Live RGB"),(f.bgr.shape[1]+12,"Live depth")):
            cv2.putText(view,title,(x,30),0,.72,(20,20,20),4,cv2.LINE_AA)
            cv2.putText(view,title,(x,30),0,.72,(245,245,245),1,cv2.LINE_AA)
        alignment_snapshot(f,view)
        if f.timestamp_s>=next_status:
            publish("positioning",timestamp_s=f.timestamp_s,depth_frame_index=f.metadata["depth_frame_index"],
                    valid_depth_fraction=float((f.depth_mm>0).mean()),message=message)
            next_status=f.timestamp_s+.5
        key=show(view)
        if requested("align-ready") or key in (10,13):
            return


def live_view(cam,tracker,original_keys,baseline,dashboard,folder,profile,*,start_editor=False,start_study=False,
              empty_bgr=None):
    from .editor import WhiteEditor
    from .white_layout import apply_adjustments,read_adjustments,save_adjustments,settings_match
    offsets=read_adjustments(WHITE_SETTINGS,original_keys,profile)
    keys=apply_adjustments(original_keys,offsets,profile)
    extractor=SurfaceExtractor(keys,baseline)
    detection=LiveDetection(keys)
    recent_events=deque(maxlen=12)
    check=None
    next_status=0.
    editor=WhiteEditor(original_keys,offsets,profile) if start_editor else None
    edit_requested=False
    study_requested=start_study
    notice=""
    saved=settings_match(WHITE_SETTINGS,original_keys,profile)

    def mouse(event,x,y,flags,param):
        nonlocal edit_requested,study_requested
        if editor is not None:
            editor.handle_mouse(event,x,y,flags,param)
        elif event==cv2.EVENT_LBUTTONUP and 924<=x<=1109 and 6<=y<=45:
            edit_requested=True
        elif event==cv2.EVENT_LBUTTONUP and 370<=x<=550 and 6<=y<=45:
            study_requested=True

    cv2.setMouseCallback(WINDOW,mouse)
    while True:
        f=cam.read()
        if requested("realign"):
            return "reposition"
        if edit_requested:
            editor=WhiteEditor(original_keys,offsets,profile)
            edit_requested=False
            next_status=0.
        if editor is not None:
            show(editor.draw(f))
            if editor.outcome in ("save","cancel"):
                if editor.outcome=="save":
                    save_adjustments(WHITE_SETTINGS,original_keys,profile,editor.adjustments)
                    offsets=read_adjustments(WHITE_SETTINGS,original_keys,profile)
                    keys=apply_adjustments(original_keys,offsets,profile)
                    extractor=SurfaceExtractor(keys,baseline)
                    detection=LiveDetection(keys)
                    check=None
                    recent_events.clear()
                    dashboard=Dashboard()
                    saved=True
                editor=None
                next_status=0.
            if f.timestamp_s>=next_status:
                publish("editing_white_keys" if editor else "live_preview",timestamp_s=f.timestamp_s,
                        depth_frame_index=f.metadata["depth_frame_index"],settings_saved=saved)
                next_status=f.timestamp_s+2.
            continue
        if requested("anchor"):
            if keys[0].midi is None:
                from .live_anchor import measure_pitch
                pitch=measure_pitch(cam,tracker,keys,extractor,profile,LIVE/"pitch-anchor.json")
                if pitch is not None:
                    original_keys=load_keys(empty_bgr,anchor_midi=pitch,profile=profile)
                    offsets=read_adjustments(WHITE_SETTINGS,original_keys,profile)
                    keys=apply_adjustments(original_keys,offsets,profile)
                    saved=settings_match(WHITE_SETTINGS,original_keys,profile)
                    notice=""
                else:
                    notice="Pitch not confirmed. Continue with relative key labels."
                tracker.set_reference(baseline.median_mm)
                extractor=SurfaceExtractor(keys,baseline)
                detection=LiveDetection(keys)
                recent_events.clear()
                dashboard=Dashboard()
                check=None
                next_status=0.
            continue
        trigger=LIVE/"study.request"
        if study_requested or trigger.exists():
            trigger.unlink(missing_ok=True)
            study_requested=False
            from .study import run_live_study
            result=run_live_study(cam,tracker,original_keys,profile,folder)
            notice=result.get("reason","")
            tracker.set_reference(baseline.median_mm)
            extractor=SurfaceExtractor(keys,baseline)
            detection=LiveDetection(keys)
            check=None
            recent_events.clear()
            dashboard=Dashboard()
            cv2.setMouseCallback(WINDOW,mouse)
            continue
        reload_request=LIVE/"reload-detector.request"
        if reload_request.exists():
            reload_request.unlink(missing_ok=True)
            try:
                detection=LiveDetection(keys)
                notice=""
            except (OSError,ValueError) as exc:
                notice=f"Could not load detector: {exc}"
        hands,mask,features=observe(f,tracker,extractor,keys)
        events=detection.update(f.timestamp_s,hands,features)
        recent_events.extend(events)
        if requested("placement-check"):
            from .placement_check import PlacementCheck
            check=PlacementCheck(keys)
            next_status=0.
        if check is not None:
            check.update(f,hands,features,events)
        if f.timestamp_s>=next_status:
            publish("live_preview",directory=str(folder),timestamp_s=f.timestamp_s,
                    depth_frame_index=f.metadata["depth_frame_index"],detected_hands=len(hands),settings_saved=saved,
                    detector=detection.mode,press_count=detection.press_count,states=detection.states,
                    reliable_notes=[n for n,r in features.items() if r["reliable"]],
                    delta_mm={n:r["delta_mm"] for n,r in features.items()},
                    visible_fingers=[{"hand":h["handedness"],"mapped":[t.get("mapped_note") for t in h["fingers"]]}
                                     for h in hands],
                    recent_events=list(recent_events),pitch_verified=keys[0].midi is not None,
                    placement_check=check.summary() if check is not None else None)
            next_status=f.timestamp_s+2.
        text=("Saved white-key edges applied." if saved else
              "Keyboard position changed. Check the automatic outlines." if WHITE_SETTINGS.exists() else
              "Automatic white-key outlines.")
        instruction=(check.instruction if check is not None else "") or detection.message(f.timestamp_s)
        image=dashboard.draw(f,keys,hands,mask,features,instruction,
                            notice or f"{text}  |  {detection.press_count} presses  |  R repositions  |  Q closes",
                            key_states=detection.states)
        cv2.rectangle(image,(370,6),(550,45),(80,75,56),-1)
        cv2.putText(image,"Record study",(389,32),cv2.FONT_HERSHEY_SIMPLEX,.55,(240,250,245),1,cv2.LINE_AA)
        cv2.rectangle(image,(924,6),(1109,45),(73,79,60),-1)
        cv2.putText(image,"Edit white keys",(938,32),cv2.FONT_HERSHEY_SIMPLEX,.55,(240,250,245),1,cv2.LINE_AA)
        alignment_snapshot(f,image)
        key=show(image)
        if key in (ord("e"),ord("E")):
            edit_requested=True
        elif key in (ord("s"),ord("S")):
            study_requested=True
        elif key in (ord("r"),ord("R")):
            return "reposition"
        elif key in (ord("a"),ord("A")) and keys[0].midi is None:
            (LIVE/"anchor.request").touch()


def monitor_camera(cam, folder, manifest, *, positioning=False, start_editor=False, start_study=False):
    from .live_anchor import restore_pitch
    from .white_layout import apply_adjustments,read_adjustments
    anchor_path=LIVE/"pitch-anchor.json"
    next_status=0.
    message="Checking the current keyboard. Clear the keys for a moment."
    while True:
        if requested("realign") or positioning:
            LIVE.mkdir(parents=True,exist_ok=True)
            tmp=anchor_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(pitch_verified=False)),encoding="utf-8")
            tmp.replace(anchor_path)
            position_camera(cam)
            positioning=False
            next_status=0.
            message="Measuring the new position. Keep your hands clear."
        f=cam.read()
        view=screen(f,message)
        alignment_snapshot(f,view)
        if f.timestamp_s>=next_status:
            publish("aligning",message=message,timestamp_s=f.timestamp_s,
                    depth_frame_index=f.metadata["depth_frame_index"],
                    valid_depth_fraction=float((f.depth_mm>0).mean()),baseline_frames=0)
            next_status=f.timestamp_s+1.
        if show(view) in (ord("r"),ord("R")):
            positioning=True
            continue
        try:
            profile=calibrate_layout(f.bgr,f.depth_mm)
        except ValueError as exc:
            message=str(exc)
            continue
        with HandTracker(registration=profile["registration"]) as tracker:
            empty=[]
            while len(empty)<BASE_FRAMES:
                f=cam.read()
                hands,_=tracker.observe(f.bgr,f.depth_mm,f.timestamp_s)
                if hands:
                    message="Lift your hands. Waiting for an empty keyboard."
                    break
                empty.append(f)
                view=screen(f,f"Measuring current key surfaces   {len(empty)}/{BASE_FRAMES}")
                alignment_snapshot(f,view)
                if f.timestamp_s>=next_status:
                    publish("aligning",message="Measuring empty keys",timestamp_s=f.timestamp_s,
                            depth_frame_index=f.metadata["depth_frame_index"],baseline_frames=len(empty))
                    next_status=f.timestamp_s+.5
                if show(view) in (ord("r"),ord("R")) or requested("realign"):
                    positioning=True
                    break
            if len(empty)<BASE_FRAMES or positioning:
                continue
            try:
                verified=calibrate_layout(f.bgr,f.depth_mm)
                if not same_measured_group(profile,verified):
                    raise ValueError("Keyboard moved during measurement. Keep it still.")
                pitch=restore_pitch(profile,anchor_path,manifest)
                keys=load_keys(f.bgr,anchor_midi=pitch,profile=profile)
                offsets=read_adjustments(WHITE_SETTINGS,keys,profile)
                measured_keys=apply_adjustments(keys,offsets,profile)
                baseline=stable_baseline(empty,measured_keys)
            except ValueError as exc:
                message=str(exc)
                continue
            tracker.set_reference(baseline.median_mm)
            alignment=dict(profile=profile,keys=key_manifest(measured_keys),pitch_verified=pitch is not None,
                           baseline_frames=len(empty),start_host_s=empty[0].timestamp_s,end_host_s=f.timestamp_s)
            tmp=LIVE/"measured-alignment.tmp"
            tmp.write_text(json.dumps(alignment,allow_nan=False),encoding="utf-8")
            tmp.replace(LIVE/"measured-alignment.json")
            result=live_view(cam,tracker,keys,baseline,Dashboard(),folder,profile,
                             start_editor=start_editor,start_study=start_study,empty_bgr=f.bgr)
            positioning=result=="reposition"
            start_editor=start_study=False


def resume_monitor(folder=None, *, start_editor=False,start_study=False,positioning=False):
    if folder is None:
        folders=sorted((ROOT/"sessions").glob("*/manifest.json"),reverse=True)
        for candidate in folders:
            if json.loads(candidate.read_text(encoding="utf-8")).get("pitch_verified"):
                folder=candidate.parent
                break
    manifest=json.loads((folder/"manifest.json").read_text(encoding="utf-8")) if folder else {}
    cv2.namedWindow(WINDOW,cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW,1140,650)
    try:
        while True:
            try:
                with Camera() as cam:
                    monitor_camera(cam,folder,manifest,positioning=positioning,
                                   start_editor=start_editor,start_study=start_study)
            except CAMERA_ERRORS as error:
                publish("reconnecting",message=str(error))
                panel=np.full((704,1120,3),28,np.uint8)
                cv2.putText(panel,"Waiting for Astra Pro to reconnect...",(60,330),0,1,(225,230,235),2)
                cv2.putText(panel,str(error)[:110],(60,378),0,.5,(195,195,195),1)
                for _ in range(12):
                    show(panel)
                    time.sleep(.075)
    finally:
        cv2.destroyAllWindows()


def observe(frame, tracker, extractor, keys):
    hands,mask = tracker.observe(frame.bgr,frame.depth_mm,frame.timestamp_s)
    features = extractor.measure(frame.depth_mm,mask)
    associate(keys,hands,features)
    return hands,mask,features


def stable_baseline(frames, keys):
    # Judge only the key surfaces, so a moving background cannot reject a quiet keyboard.
    raw = [f.depth_mm for f in frames]
    baseline = Baseline.from_frames(raw)
    ext = SurfaceExtractor(keys,baseline)
    blank = np.zeros(raw[0].shape,bool)
    active = [k.note for k in keys if k.key_type == "white"]
    for depth in (raw[0],raw[len(raw)//2],raw[-1]):
        values = ext.measure(depth,blank)
        for note in active:
            row = values[note]
            if not row["reliable"] or abs(row["delta_mm"]) > max(4., 3*(row["noise_mm"] or 0)):
                raise ValueError("White surface coverage or stability is too low. Clear the keys and retry.")
    return baseline


def run(args):
    from .white_layout import apply_adjustments,read_adjustments
    plan = read_plan(args.plan)
    if args.static_seconds:
        plan = [["static_probe",args.static_seconds,"Hardware stream check. Leave the keys clear."]]
    args.output.mkdir(parents=True,exist_ok=True)
    cv2.namedWindow(WINDOW,cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW,1140,650)
    dashboard, started = Dashboard(), args.armed or bool(args.static_seconds)
    request=LIVE/"start-unlabeled.request"
    request.unlink(missing_ok=True)
    publish("opening_camera")
    try:
        with ExitStack() as ctx:
            cam = ctx.enter_context(Camera())
            profile = None
            while profile is None:
                f = cam.read()
                if not started:
                    started = show(screen(f,"Clear the keys. SPACE starts setup. Q closes.")) == 32
                    continue
                try:
                    profile = calibrate_layout(f.bgr,f.depth_mm)
                except ValueError as e:
                    publish("checking_geometry",message=str(e))
                    show(screen(f,str(e)[:125]))
                    if args.static_seconds:
                        raise
            automatic = load_keys(f.bgr, profile=profile)
            offsets = read_adjustments(WHITE_SETTINGS,automatic,profile)
            initial_keys = apply_adjustments(automatic,offsets,profile)
            publish("baseline",key_count=len(initial_keys))
            tracker = ctx.enter_context(HandTracker(registration=profile["registration"]))
            empty = deque(maxlen=BASE_FRAMES)
            problem = ""
            while True:
                f = cam.read()
                hands,_ = tracker.observe(f.bgr,f.depth_mm,f.timestamp_s)
                if hands:
                    empty.clear()
                    problem = "Remove both hands."
                else:
                    empty.append(f)
                show(screen(f,f"Measuring empty keys   {len(empty)}/{BASE_FRAMES}   {problem}"))
                if len(empty)==BASE_FRAMES:
                    try:
                        baseline = stable_baseline(empty,initial_keys)
                        break
                    except ValueError as e:
                        if args.static_seconds:
                            raise
                        problem,empty = str(e),deque(maxlen=BASE_FRAMES)
            tracker.set_reference(baseline.median_mm)
            anchor = PitchAnchor()
            sampler = SurfaceExtractor(initial_keys,baseline)
            midi, next_scan = None, 0.
            resting_frames = 0
            if not args.static_seconds:
                while anchor.result is None:
                    if midi is None and time.monotonic() >= next_scan:
                        devices = list_inputs()
                        next_scan = time.monotonic()+1.
                        if args.midi is not None or len(devices)==1:
                            device_id = args.midi if args.midi is not None else devices[0][0]
                            midi = ctx.enter_context(MidiInput(device_id))
                    f = cam.read()
                    hands,mask,features = observe(f,tracker,sampler,initial_keys)
                    target = initial_keys[0].note
                    measured = features[target]
                    placed = any(t.get("mapped_note")==target for h in hands for t in h["fingers"])
                    moved = measured["reliable"] and measured["delta_mm"] > max(3.,3*(measured["noise_mm"] or 0))
                    anchor.update(midi.drain() if midi else [], bool(placed or moved))
                    msg = anchor.message if midi else "Connect the keyboard USB cable for MIDI labels."
                    if args.hand_start and midi is None:
                        over_keys = any(sum(bool(t.get("candidate_notes")) for t in h["fingers"])>=2 for h in hands)
                        resting_frames = resting_frames+1 if over_keys else 0
                        msg = "Rest one hand on the five outlined white keys to begin. This run has no MIDI labels."
                    if time.monotonic() >= next_scan-0.08 or midi is not None and int(f.timestamp_s*5)%5==0:
                        publish("waiting_for_hand_or_anchor",notes=[k.note for k in initial_keys],
                            detected_hands=len(hands),midi=midi.name if midi else None)
                    key = show(dashboard.draw(f,initial_keys,hands,mask,features,msg,
                        "Setup only | U begins an explicitly unlabeled recording | Q closes",anchor=target))
                    if key in (ord("u"),ord("U")) or resting_frames >= 5 or request.exists():
                        break
            channel, pitch = anchor.result or (None,None)
            automatic = load_keys(empty[-1].bgr,anchor_midi=pitch,profile=profile)
            keys = apply_adjustments(automatic,offsets,profile)
            extractor = SurfaceExtractor(keys,baseline)
            if not any(k.key_type=="black" for k in keys):
                plan = [step for step in plan if step[0]!="black"]
            if shutil.disk_usage(args.output).free < (0.2 if args.static_seconds else 7)*1024**3:
                raise OSError("Insufficient disk space for the lossless experiment")
            session_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            folder = args.output/session_id
            manifest = dict(session_id=session_id, source="astra_pro_hardware", camera=cam.description,
                os=platform.platform(), input_device=midi.name if midi else None,
                midi_start_bracket_s=midi.start_bracket_s if midi else None,
                midi_anchor_channel=channel, anchor_midi=pitch, pitch_verified=pitch is not None,
                setup_profile=profile, keys=key_manifest(keys), environment=args.environment,
                baseline_frames=BASE_FRAMES, plan=plan, phase_cues_are_labels=False,
                white_adjustments=offsets,geometry_scope="five_white_keys")
            print(f"Session: {folder}",flush=True)
            publish("recording",directory=str(folder))
            completed = False
            origin = last = None
            times = deque(maxlen=31)
            play_frames = 0
            counts,held = 0,set()
            try:
                with SessionWriter(folder,manifest) as writer:
                    zero_mask = np.zeros(empty[0].depth_mm.shape,bool)
                    for frame in empty:
                        writer.append(frame,[],zero_mask,{},"baseline")
                    while True:
                        f = cam.read()
                        if origin is None:
                            origin=f.timestamp_s
                        last=f.timestamp_s
                        task=step_at(plan,last-origin)
                        if task is None:
                            completed=True
                            break
                        phase,left,instruction=task
                        hands,mask,features=observe(f,tracker,extractor,keys)
                        if midi:
                            for event in midi.drain():
                                writer.add_midi(event)
                                if event["kind"]=="KEY_DOWN":
                                    counts+=1
                                    held.add((event["channel"],event["note"]))
                                elif event["kind"]=="KEY_UP":
                                    held.discard((event["channel"],event["note"]))
                        writer.append(f,hands,mask,features,phase)
                        play_frames += 1
                        times.append(last)
                        if play_frames%20==0:
                            publish("recording",directory=str(folder),phase=phase,elapsed_s=last-origin,
                                    detected_hands=len(hands),midi_downs=counts)
                        fps=(len(times)-1)/(times[-1]-times[0]) if len(times)>1 else 0.
                        label=f"MIDI {counts} downs, held {','.join(str(p) for _,p in sorted(held)) or '-'}" if midi else "No MIDI labels"
                        text=f"Saving  {last-origin:.0f}s | {left}s in task | {fps:.1f} fps | {label} | Q saves and stops"
                        show(dashboard.draw(f,keys,hands,mask,features,instruction,text))
                    if midi:
                        for event in midi.drain():
                            writer.add_midi(event)
            finally:
                if (folder/"manifest.json").exists():
                    status=dict(completed=completed,play_started_host_s=origin,last_host_s=last,
                                play_frames=play_frames,
                                play_fps=(play_frames-1)/(times[-1]-origin) if play_frames>=2 else None,
                                audit=audit_session(folder))
                    (folder/"summary.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
                    publish("complete" if completed else "interrupted",directory=str(folder),play_frames=play_frames)
            if completed and not args.static_seconds and not args.close_after:
                if midi is not None:
                    midi.close()
                try:
                    result=live_view(cam,tracker,automatic,baseline,dashboard,folder,profile,empty_bgr=empty[-1].bgr)
                    if result=="reposition":
                        monitor_camera(cam,folder,manifest,positioning=True)
                except CAMERA_ERRORS:
                    cam.close()
                    resume_monitor(folder)
            return folder
    finally:
        cv2.destroyAllWindows()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"sessions")
    p.add_argument("--plan",type=Path,default=ROOT/"configs/feasibility.json")
    p.add_argument("--environment",default="unspecified")
    p.add_argument("--armed",action="store_true",help="Start a hands-free setup immediately")
    p.add_argument("--monitor-session",type=Path,help="Keep the live dashboard open using this fixed-position reference")
    p.add_argument("--monitor",action="store_true",help="Locate the current keyboard and restore saved white-key edges")
    p.add_argument("--position",action="store_true",help="Show full RGB and depth while positioning the instrument")
    p.add_argument("--edit",action="store_true",help="Open the live white-key editor after setup")
    p.add_argument("--study",action="store_true",help="Prepare three guided takes for training, validation and testing")
    p.add_argument("--close-after",action="store_true",help="Close the window after recording instead of keeping the camera visible")
    p.add_argument("--hand-start",action="store_true",help="When MIDI is absent, placing a hand on the keys starts an unlabeled pilot")
    p.add_argument("--midi",type=int,help="WinMM input index if multiple devices are present")
    p.add_argument("--static-seconds",type=float,help="Real hands-off hardware stream check without playing or MIDI labels")
    args=p.parse_args()
    if args.static_seconds is not None and args.static_seconds<=0:
        p.error("--static-seconds must be positive")
    try:
        if args.monitor_session or args.monitor or args.edit or args.study or args.position:
            resume_monitor(args.monitor_session,start_editor=args.edit,start_study=args.study,positioning=args.position)
        else:
            run(args)
    except KeyboardInterrupt:
        print("Window closed. Committed frames have been saved.")
    except Exception as error:
        publish("error",message=str(error))
        raise


if __name__=="__main__":
    main()
