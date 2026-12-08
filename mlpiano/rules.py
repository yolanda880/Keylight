"""Causal white-key rule baseline. MIDI is read only after detector replay."""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .archive import _open_session, audit_session, read_midi


DEFAULT_CONFIG = Path(__file__).resolve().parents[1]/"configs"/"rule_baseline.json"


@dataclass(frozen=True)
class Evidence:
    state: str  # down, up, neutral (visible hysteresis band), unknown
    confidence: float = 0.


@dataclass(frozen=True)
class KeyEvent:
    key_id: str
    event_type: str
    timestamp_s: float
    confidence: float
    first_evidence_s: float | None


def surface_evidence(features, config):
    if not features or not features.get("reliable"):
        return Evidence("unknown")
    visible = features.get("visible_fraction",0.)
    delta, noise = features.get("delta_mm"), features.get("noise_mm")
    if visible < config["min_visible_fraction"] or delta is None or noise is None:
        return Evidence("unknown")
    patches = [value for name,value in features.items() if name.endswith("_delta_mm")
               and name.removesuffix("_delta_mm")+"_visible_fraction" in features and value is not None]
    minimum = config["min_regions"]
    if len(patches)<minimum:
        return Evidence("unknown")
    press = max(config["press_floor_mm"],config["press_noise_sigmas"]*noise)
    release = max(config["release_floor_mm"],config["release_noise_sigmas"]*noise)
    # Two spatial witnesses plus an across-region median. A single resting
    # or moving fingertip cannot vote for the entire key from its own depth.
    state, votes = "neutral", 0
    if delta >= press:
        votes=sum(value>=press for value in patches)
        if votes>=minimum:
            state="down"
    elif abs(delta)<=release:
        votes=sum(abs(value)<=release for value in patches)
        if votes>=minimum:
            state="up"
    return Evidence(state,float(visible*votes/len(patches)))


class KeyMachine:
    """Transitions may be driven by any classifier producing Evidence.

    CANCEL discards a held input whose observation expired. A later observed
    release rearms the key without claiming an observed release for that input.
    Call update with unknown at heartbeat times when no camera frame arrives.
    """
    def __init__(self, key_id, config):
        self.key_id, self.config = key_id, config
        self.state="IDLE"
        self.down=False
        self.armed=True
        self.last_observed=None
        self.last_time=None
        self.streak=None
        self.count=0
        self.first=None

    def update(self, stamp, evidence):
        if not np.isfinite(stamp) or self.last_time is not None and stamp<=self.last_time:
            raise ValueError("Key timestamps must be strictly increasing")
        if evidence.state not in ("down","up","neutral","unknown"):
            raise ValueError("Unrecognized classifier observation")
        out=[]
        gap = self.last_time is not None and stamp-self.last_time>self.config["max_confirmation_gap_s"]
        self.last_time=stamp
        if self.last_observed is not None and stamp-self.last_observed>=self.config["unknown_timeout_s"]:
            if self.down:
                out.append(KeyEvent(self.key_id,"CANCEL",stamp,0.,None))
            self.armed=self.down=False
            self.count=0
            self.last_observed=None
        if evidence.state=="unknown":
            self.count=0
            self.state="UNKNOWN"
            return out
        self.last_observed=stamp
        if gap or self.streak!=evidence.state or self.count==0:
            self.streak=evidence.state
            self.count=0
            self.first=stamp
        self.count+=1
        stable=self.count>=self.config["confirmation_frames"]
        self.state="HELD" if self.down else ("IDLE" if self.armed else "UNKNOWN")
        if stable and evidence.state=="down" and self.armed and not self.down:
            self.down=True
            self.state="PRESSED"
            out.append(KeyEvent(self.key_id,"KEY_DOWN",stamp,evidence.confidence,self.first))
        elif stable and evidence.state=="up":
            if self.down:
                self.state="RELEASED"
                out.append(KeyEvent(self.key_id,"KEY_UP",stamp,evidence.confidence,self.first))
            elif not self.armed:
                self.state="IDLE"
            self.down=False
            self.armed=True
        return out


class RuleDetector:
    def __init__(self, white_note_ids, config):
        self.config=config
        self.machines={note:KeyMachine(note,config) for note in white_note_ids}

    def update(self, timestamp_s, features):
        events=[]
        for note,machine in self.machines.items():
            events.extend(machine.update(timestamp_s,surface_evidence(features.get(note),self.config)))
        return events


def match_edges(detected, reference, tolerance_s):
    """Sorted one-pitch one-edge timestamps. Maximize matches, then minimize |dt|."""
    n,m=len(detected),len(reference)
    values=[[(0,0.)]*(m+1) for _ in range(n+1)]
    path=np.zeros((n+1,m+1),np.uint8)
    for i in range(1,n+1):
        for j in range(1,m+1):
            candidate,choice=values[i-1][j],1
            if values[i][j-1]>candidate:
                candidate,choice=values[i][j-1],2
            dt=abs(detected[i-1]-reference[j-1])
            if dt<=tolerance_s:
                matched=(values[i-1][j-1][0]+1,values[i-1][j-1][1]-dt)
                if matched>=candidate:
                    candidate,choice=matched,3
            values[i][j],path[i,j]=candidate,choice
    pairs=[]
    i,j=n,m
    while i and j:
        choice=path[i,j]
        if choice==3:
            pairs.append((i-1,j-1))
            i-=1
            j-=1
        elif choice==1:
            i-=1
        else:
            j-=1
    return list(reversed(pairs))


def _metrics(true_positive, false_positive, false_negative, offsets):
    precision=true_positive/(true_positive+false_positive) if true_positive+false_positive else None
    recall=true_positive/(true_positive+false_negative) if true_positive+false_negative else None
    denom=2*true_positive+false_positive+false_negative
    latency=None
    if offsets:
        latency=dict(signed_median=float(np.median(offsets)),
                     signed_min=float(np.min(offsets)),signed_max=float(np.max(offsets)),
                     absolute_p95=float(np.percentile(np.abs(offsets),95)))
    return dict(matched=true_positive,extra=false_positive,missed=false_negative,
                precision=precision,recall=recall,f1=2*true_positive/denom if denom else None,
                latency_ms=latency)


def compare_events(events,references,notes,tolerance_s):
    scores={}
    for kind in ("KEY_DOWN","KEY_UP"):
        details={}
        all_dt=[]
        n_pred=n_ref=0
        for name,pitch in notes.items():
            pred=sorted(e.timestamp_s for e in events if e.key_id==name and e.event_type==kind)
            ref=sorted(e["timestamp_s"] for e in references if e["note"]==pitch and e["kind"]==kind)
            matches=match_edges(pred,ref,tolerance_s)
            dt=[(pred[i]-ref[j])*1000 for i,j in matches]
            used_pred={i for i,_ in matches}
            used_ref={j for _,j in matches}
            details[name]=dict(matched=len(matches),offsets_ms=dt,
                               missed_timestamps_s=[t for j,t in enumerate(ref) if j not in used_ref],
                               extra_timestamps_s=[t for i,t in enumerate(pred) if i not in used_pred])
            n_pred+=len(pred)
            n_ref+=len(ref)
            all_dt.extend(dt)
        scores[kind]=dict(**_metrics(len(all_dt),n_pred-len(all_dt),n_ref-len(all_dt),all_dt),
                          per_key=details)
    return scores


def replay_rules(session,config_path,score=True):
    cfg=json.loads(Path(config_path).read_text(encoding="utf-8"))
    manifest=json.loads((session/"manifest.json").read_text(encoding="utf-8"))
    notes={k["note"]:k.get("midi") for k in manifest["keys"] if k["key_type"]=="white"}
    detector=RuleDetector(notes,cfg)
    events=[]
    unknown=Counter()
    compute_s=0.
    count=0
    first=last=None
    # Only general features enter inference. Phase names and MIDI are not
    # supplied. Calibration rows have no surface features.
    db=_open_session(session)
    try:
        for stamp,payload in db.execute("SELECT host_s, json_extract(analysis,'$.features') FROM frames ORDER BY frame_id"):
            feat=json.loads(payload)
            if not feat:
                continue
            first=stamp if first is None else first
            last=stamp
            start=time.perf_counter()
            events.extend(detector.update(stamp,feat))
            compute_s+=time.perf_counter()-start
            unknown.update(note for note,mach in detector.machines.items() if mach.state=="UNKNOWN")
            count+=1
    finally:
        db.close()
    result=dict(rule_version=cfg["version"],config=cfg,
                config_sha256=hashlib.sha256(Path(config_path).read_bytes()).hexdigest(),
                algorithm_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                session_id=manifest["session_id"],source=manifest.get("source"),
                interpretation="Single-site replay of recorded features. Thresholds frozen before first scored replay. No independent performance claim.",
                input="Visible per-region key depth, noise and coverage only. White keys only.",
                frames=count,first_s=first,last_s=last,
                capture_fps=(count-1)/(last-first) if count>1 else None,
                rule_cpu_ms_per_frame=1000*compute_s/count if count else None,
                unknown_frame_counts={k:unknown[k] for k in notes},
                event_clock="Host frame timestamps at confirmation. MIDI reference uses host callback time.",
                events=[e.__dict__ for e in events],score=None)
    if score:
        audit=audit_session(session)
        if manifest.get("pitch_verified") and manifest.get("midi_anchor_channel") is not None and audit["midi"]["balanced_notes_in_capture"]:
            references=[e for e in read_midi(session) if e.get("channel")==manifest["midi_anchor_channel"] and e["kind"] in ("KEY_DOWN","KEY_UP")]
            result["excluded_reference_edges_outside_white_keys"]=sum(e["note"] not in notes.values() for e in references)
            result["score"]=compare_events(events,references,notes,cfg["event_tolerance_s"])
        else:
            result["evaluation_status"]="MIDI reference missing, unverified, or incomplete"
    return result


def main():
    parser=argparse.ArgumentParser(description="Replay the frozen white-key depth baseline.")
    parser.add_argument("session",type=Path)
    parser.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--no-score",action="store_true",help="Run inference without loading any reference events")
    args=parser.parse_args()
    result=replay_rules(args.session,args.config,not args.no_score)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print(f"Saved {len(result['events'])} events from {result['frames']} frames to {args.output}")


if __name__=="__main__":
    main()
