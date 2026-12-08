"""Compare the actual camera event stream and dispatch clock to independent MIDI."""
import argparse
from bisect import bisect_right
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from .archive import _open_session, audit_session, read_midi
from .rules import match_edges


STAGES = {"first_evidence":"first_evidence_s", "confirmation":"timestamp_s", "dispatch":"dispatch_host_s"}
EDGES = ("KEY_DOWN","KEY_UP")


def distribution(values):
    if not values:
        return None
    return dict(n=len(values),signed_min=float(np.min(values)),signed_p50=float(np.median(values)),
                signed_p95=float(np.percentile(values,95)),signed_max=float(np.max(values)),
                absolute_p95=float(np.percentile(np.abs(values),95)))


def _read_log(path, frames, mode, keys):
    rows, errors, held = [], [], {}
    if not path.is_file():
        return rows, ["Missing live_events.jsonl"], []
    last_frame = last_dispatch = -math.inf
    with path.open(encoding="utf-8") as log:
        for line_no,line in enumerate(log,1):
            try:
                row=json.loads(line)
                note,kind=row["key_id"],row["event_type"]
                stamp,dispatch,first=row["timestamp_s"],row["dispatch_host_s"],row["first_evidence_s"]
                if (note not in keys or kind not in (*EDGES,"CANCEL") or row["detector"]!=mode
                        or stamp not in frames or not math.isfinite(dispatch) or dispatch<stamp
                        or stamp<last_frame or dispatch<last_dispatch):
                    raise ValueError("invalid key, mode, event type, or camera/dispatch clock")
                if kind in EDGES and (first not in frames or first>stamp):
                    raise ValueError("first evidence is missing or outside the causal frame interval")
                if kind=="CANCEL" and first is not None:
                    raise ValueError("a cancelled key cannot have observed release evidence")
                if kind=="KEY_DOWN":
                    if note in held:
                        raise ValueError("duplicate press without release or cancellation")
                    held[note]=stamp
                elif note not in held:
                    raise ValueError("release or cancellation before an observed press")
                else:
                    del held[note]
                rows.append(row)
                last_frame,last_dispatch=stamp,dispatch
            except (KeyError,TypeError,ValueError,AttributeError) as error:
                errors.append(f"Line {line_no}: {error}")
    return rows, errors, sorted(held)


def _counts():
    return dict(matched=0,extra=0,missed=0,offsets=[])


def _summarize(counts):
    tp,fp,fn=(counts[k] for k in ("matched","extra","missed"))
    denom=2*tp+fp+fn
    return dict(matched=tp,extra=fp,missed=fn,precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,f1=2*tp/denom if denom else None,
                matched_minus_midi_ms=distribution(counts["offsets"]))


def _score(rows,refs,notes,stamps,phases,tolerance):
    # Match across a phase boundary before attributing outcomes. A correct edge
    # around a changing instruction must not become two timing errors.
    def phase_at(stamp):
        return phases[max(0,bisect_right(stamps,stamp)-1)]
    result={}
    for stage,field in STAGES.items():
        by_edge={}
        for kind in EDGES:
            total=_counts()
            by_phase={name:_counts() for name in dict.fromkeys(phases)}
            by_key={}
            for note,pitch in notes.items():
                truth=[e["timestamp_s"] for e in refs if e["kind"]==kind and e["note"]==pitch]
                events=sorted((e for e in rows if e["key_id"]==note and e["event_type"]==kind),key=lambda e:e[field])
                pairs=match_edges([e[field] for e in events],truth,tolerance)
                used_pred={i for i,j in pairs}
                used_ref={j for i,j in pairs}
                local=_counts()
                for i,j in pairs:
                    for sink in (total,local,by_phase[phase_at(truth[j])]):
                        sink["matched"]+=1
                        sink["offsets"].append(1000*(events[i][field]-truth[j]))
                for j,r in enumerate(truth):
                    if j not in used_ref:
                        for sink in (total,local,by_phase[phase_at(r)]):
                            sink["missed"]+=1
                for i,event in enumerate(events):
                    if i not in used_pred:
                        for sink in (total,local,by_phase[phase_at(event["timestamp_s"])]):
                            sink["extra"]+=1
                by_key[note]=_summarize(local)
            by_edge[kind]={**_summarize(total),"by_phase":{p:_summarize(c) for p,c in by_phase.items()},
                           "by_key":by_key}
        result[stage]=by_edge
    return result


def _quiet(rows,refs,notes,stamps,phases,tolerance):
    down,contact={},[]
    for e in refs:
        if e["kind"]=="KEY_DOWN":
            down[e["note"]]=e["timestamp_s"]
        elif e["kind"]=="KEY_UP":
            contact.append((down.pop(e["note"])-tolerance,e["timestamp_s"]+tolerance))
    merged=[]
    for lo,hi in sorted(contact):
        if merged and lo<=merged[-1][1]:
            merged[-1]=(merged[-1][0],max(merged[-1][1],hi))
        else:
            merged.append((lo,hi))
    starts=[0]+[i for i in range(1,len(stamps)) if phases[i]!=phases[i-1]]
    segments=[]
    for j,i in enumerate(starts):
        if phases[i] not in ("rest","touch","clear"):
            continue
        cursor=stamps[i]
        end=stamps[starts[j+1]] if j+1<len(starts) else stamps[-1]
        for lo,hi in merged:
            if hi<=cursor or lo>=end:
                continue
            if lo>cursor:
                segments.append((cursor,lo))
            cursor=min(end,hi)
        if cursor<end:
            segments.append((cursor,end))
    seconds=sum(hi-lo for lo,hi in segments)
    camera_gaps=[(a,b) for a,b in zip(stamps,stamps[1:]) if b-a>tolerance]
    gap_seconds=sum(max(0.,min(hi,b)-max(lo,a)) for lo,hi in segments for a,b in camera_gaps)
    false=Counter(e["key_id"] for e in rows if e["event_type"]=="KEY_DOWN"
                  and any(lo<=e["timestamp_s"]<hi for lo,hi in segments))
    return dict(midi_confirmed_quiet_s=seconds,phases=["rest","touch","clear"],boundary_guard_s=tolerance,
                quiet_s_spanning_camera_gaps=gap_seconds,
                per_key={note:dict(extra_downs=false[note],per_minute=60*false[note]/seconds if seconds else None)
                         for note in notes})


def _paired_timing(rows,refs,notes,limit):
    # Use the same event identities for all three latency measurements here.
    # A wider gate exposes late dispatches omitted by the accuracy score.
    result={}
    for kind in EDGES:
        delays={name:[] for name in STAGES}
        unmatched_pred=unmatched_ref=0
        for key,pitch in notes.items():
            events=[e for e in rows if e["event_type"]==kind and e["key_id"]==key]
            truth=[e["timestamp_s"] for e in refs if e["note"]==pitch and e["kind"]==kind]
            pairs=match_edges([e["timestamp_s"] for e in events],truth,limit)
            for i,j in pairs:
                for name,field in STAGES.items():
                    delays[name].append(1000*(events[i][field]-truth[j]))
            unmatched_pred+=len(events)-len(pairs)
            unmatched_ref+=len(truth)-len(pairs)
        result[kind]=dict(unmatched_predictions=unmatched_pred,unmatched_references=unmatched_ref,
                          paired_minus_midi_ms={name:distribution(v) for name,v in delays.items()})
    return dict(confirmation_pairing_limit_s=limit,edges=result)


def evaluate_live(session, tolerance_s=.150):
    if not math.isfinite(tolerance_s) or tolerance_s<=0:
        raise ValueError("Supply a finite positive matching tolerance")
    session=Path(session)
    manifest=json.loads((session/"manifest.json").read_text(encoding="utf-8"))
    summary_path=session/"summary.json"
    summary=json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    notes={k["note"]:k.get("midi") for k in manifest["keys"] if k["key_type"]=="white"}
    mode=manifest.get("live_detector_mode")
    db=_open_session(session)
    try:
        frames=[(stamp,phase,json.loads(meta)) for stamp,phase,meta in db.execute(
            "SELECT host_s,json_extract(analysis,'$.phase'),frame_meta FROM frames ORDER BY frame_id")
                if phase!="baseline"]
    finally:
        db.close()
    stamps=[t for t,_,_ in frames]
    phases=[p for _,p,_ in frames]
    rows,errors,held=_read_log(session/"live_events.jsonl",set(stamps),mode,notes)
    if not summary.get("completed"):
        errors.append("Take is partial or completion summary is missing")
    if not stamps or summary.get("play_frames")!=len(frames):
        errors.append("Missing performance frames or incomplete archive")
    if not mode:
        errors.append("No recorded live detector mode")
    if "live_event_count" in summary and summary["live_event_count"]!=len(rows):
        errors.append("Recorded dispatch count disagrees with valid JSONL rows")
    if summary.get("live_events_complete") is False:
        errors.append("Live event log was not closed as complete")
    if "live_frame_count" in summary and summary["live_frame_count"]!=len(frames):
        errors.append("Recorded inference count disagrees with performance frames")
    if "live_detector" in summary and summary["live_detector"]!=mode:
        errors.append("Summary detector disagrees with manifest")
    if stamps:
        if "live_first_host_s" in summary and summary["live_first_host_s"]!=stamps[0]:
            errors.append("First dispatched frame disagrees with archive start")
        if "live_last_host_s" in summary and summary["live_last_host_s"]!=stamps[-1]:
            errors.append("Last dispatched frame disagrees with archive end")
    quality=audit_session(session)
    if not manifest.get("pitch_verified") or not notes or any(p is None for p in notes.values()) or len(set(notes.values()))!=len(notes):
        errors.append("White-key pitches are unverified or ambiguous")
    if manifest.get("midi_anchor_channel") is None:
        errors.append("Missing anchor MIDI channel")
    if not quality["midi"]["balanced_notes_in_capture"]:
        errors.extend(quality["midi"]["issues"])
    refs=[r for r in read_midi(session) if r.get("channel")==manifest.get("midi_anchor_channel")
          and r.get("kind") in EDGES]
    if not any(r["note"] in notes.values() and r["kind"]=="KEY_DOWN" for r in refs):
        errors.append("No contacts on an anchored observed key")
    gaps=[dict(after_host_s=a,before_host_s=b,span_ms=1000*(b-a)) for a,b in zip(stamps,stamps[1:])
          if b-a>tolerance_s]
    indices=[f.get("depth_frame_index") for _,_,f in frames]
    stage_timing={}
    read_ends={t:m.get("host_end_s") for t,_,m in frames}
    for kind in EDGES:
        selected=[e for e in rows if e["event_type"]==kind]
        stage_timing[kind]=dict(
            first_to_confirmation_ms=distribution([1000*(e["timestamp_s"]-e["first_evidence_s"]) for e in selected]),
            confirmation_to_dispatch_ms=distribution([1000*(e["dispatch_host_s"]-e["timestamp_s"]) for e in selected]),
            host_read_end_to_dispatch_ms=distribution([1000*(e["dispatch_host_s"]-read_ends[e["timestamp_s"]])
                for e in selected if read_ends[e["timestamp_s"]] is not None]),
            unique_finger_candidates=sum(e.get("finger_candidate") is not None for e in selected),
            emitted=len(selected))
    return dict(session_id=manifest["session_id"],source=manifest.get("source"),split=manifest.get("split"),
                detector=mode,clock="Host read midpoint, first qualifying frame, host emission, and WinMM callback. Dispatch is detector emission in Python, not a displayed or audible response.",
                scored=not errors,issues=errors,tolerance_s=tolerance_s,performance_frames=len(frames),
                performance_fps=quality["performance_fps"],partial=not summary.get("completed",False),
                expected_log_rows=summary.get("live_event_count"),valid_log_rows=len(rows),
                persisted_event_count_available="live_event_count" in summary,
                camera_gaps_longer_than_tolerance=gaps,
                missing_device_indices_inside_performance=(sum(max(0,b-a-1) for a,b in zip(indices,indices[1:]))
                    if len(indices)>1 and all(isinstance(v,int) for v in indices) else None),
                cancelled_by_key=dict(Counter(e["key_id"] for e in rows if e["event_type"]=="CANCEL")),
                still_held_at_end=held,timing=stage_timing,
                independent_finger_labels=False,
                scope="Matched offsets use a separate same-pitch one-to-one tolerance gate at each stage. Phase labels locate instructions; ground truth is the independent MIDI channel. Unmatched dispatches remain misses/extras.",
                reference_midi_edges=len(refs),reference_outside_white_keys=sum(r["note"] not in notes.values() for r in refs),
                scores=_score(rows,refs,notes,stamps,phases,tolerance_s) if not errors else None,
                diagnostic_timing=_paired_timing(rows,refs,notes,max(.4,tolerance_s)) if not errors else None,
                quiet=_quiet(rows,refs,notes,stamps,phases,tolerance_s) if not errors else None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session",type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--tolerance-ms",type=float,default=150.)
    args=parser.parse_args()
    result=evaluate_live(args.session,args.tolerance_ms/1000)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,allow_nan=False,indent=2),encoding="utf-8")
    print(f"Live detector: {result['detector']}. Scored: {result['scored']}. Report: {args.output}")


if __name__=="__main__":
    main()
