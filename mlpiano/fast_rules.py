"""White-surface transitions confirmed by paired measurements of the same regions."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from .archive import _open_session, audit_session, read_midi
from .rules import DEFAULT_CONFIG as FROZEN_CONFIG
from .rules import Evidence, KeyMachine, RuleDetector, compare_events, surface_evidence


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "fast_rule.json"
# The surface extractor emits non-overlapping patches. Other feature families
# (e.g. finger-to-palm differences) must not substitute for a key surface.
REGIONS = ("front_left","front_right","inner_left","inner_right","middle","rear")


def _patches(row, min_fraction):
    measured = {}
    for region in REGIONS:
        if row.get(region+"_visible_fraction",0.) < min_fraction:
            continue
        values = tuple(row.get(region+suffix) for suffix in ("_delta_mm","_q25_mm","_q75_mm"))
        if all(v is not None and math.isfinite(v) for v in values):
            measured[region] = values
    return measured


class FastRuleDetector:
    """Use one-frame confirmation only on spatially and temporally supported transitions.

    Each region must have been measured on the opposite side of the transition
    recently. This prevents switching to newly visible strips from manufacturing
    the displacement. Marginal evidence goes through the frozen two-frame path.
    Call update(stamp, {}) for missing observations to advance the unknown timeout.
    """
    def __init__(self, white_note_ids, config=None):
        self.config = dict(config) if config is not None else json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
        self.immediate = dict(self.config,confirmation_frames=1)
        self.machines = {note:KeyMachine(note,self.config) for note in white_note_ids}
        self.previous = {note:{} for note in self.machines}

    def _transition(self, machine, row, current, anchor, stamp):
        cfg = self.config
        noise = row.get("noise_mm")
        delta = row.get("delta_mm")
        if noise is None or delta is None or not machine.armed:
            return None
        step = max(cfg["transition_floor_mm"],cfg["transition_noise_sigmas"]*noise)
        quiet = max(cfg["transition_quiet_band_mm"],cfg["release_noise_sigmas"]*noise)
        if machine.down:
            if abs(delta)>quiet:
                return None
        elif delta<max(cfg["press_floor_mm"],cfg["press_noise_sigmas"]*noise):
            return None
        votes=0
        for region,(mid,low,high) in current.items():
            if region not in anchor:
                continue
            before,previous = anchor[region]
            if stamp-before>cfg["max_confirmation_gap_s"]:
                continue
            if machine.down:
                agrees = previous-mid>=step and low>=-quiet and high<=quiet
            else:
                agrees = mid-previous>=step and low>=step
            votes += agrees
        if votes<cfg["min_regions"]:
            return None
        return Evidence("up" if machine.down else "down",
                        float(row["visible_fraction"]*votes/len(current)))

    def _key_evidence(self, note, row, stamp, evidence):
        return evidence

    def update(self, timestamp_s, features):
        events=[]
        for note,machine in self.machines.items():
            row=features.get(note) or {}
            evidence=surface_evidence(row,self.config)
            current = (_patches(row,self.config["transition_min_patch_visibility"])
                       if evidence.state!="unknown" else {})
            anchor=self.previous[note]
            fast=self._transition(machine,row,current,anchor,timestamp_s) if current else None
            machine.config=self.immediate if fast else self.config
            observed=self._key_evidence(note, row, timestamp_s, fast or evidence)
            change=machine.update(timestamp_s,observed)
            events.extend(change)
            if change:
                anchor.clear()
            if observed.state==("down" if machine.down else "up"):
                for region,(mid,_,_) in current.items():
                    anchor[region]=(timestamp_s,mid)
        return events


def _distribution(values):
    if not values:
        return None
    return {"count":len(values),"signed_min":float(np.min(values)),
            "signed_p50":float(np.median(values)),"signed_p95":float(np.percentile(values,95)),
            "signed_max":float(np.max(values)),"absolute_p95":float(np.percentile(np.abs(values),95))}


def _audit_edges(events, refs, notes, tolerance_s):
    """In-tolerance event scores plus explicitly descriptive same-pitch ordinal pairing."""
    score=compare_events(events,refs,notes,tolerance_s)
    for kind,detail in score.items():
        matched=[v for item in detail["per_key"].values() for v in item["offsets_ms"]]
        detail["in_tolerance_offset_ms"]=_distribution(matched)
        first,confirmed,ordinal_count=[],[],0
        for name,pitch in notes.items():
            pred=[e for e in events if e.event_type==kind and e.key_id==name]
            truth=[r["timestamp_s"] for r in refs if r["note"]==pitch and r["kind"]==kind]
            if len(pred)!=len(truth):
                continue
            ordinal_count+=len(truth)
            for e,t in zip(pred,truth):
                confirmed.append(1000*(e.timestamp_s-t))
                if e.first_evidence_s is not None:
                    first.append(1000*(e.first_evidence_s-t))
        detail["ordinal_pairs_when_counts_equal"]=ordinal_count
        detail["ordinal_first_evidence_minus_midi_ms"]=_distribution(first)
        detail["ordinal_confirmation_minus_midi_ms"]=_distribution(confirmed)
    return score


def compare_session(session, config_path=DEFAULT_CONFIG, *, score=True):
    session=Path(session)
    manifest=json.loads((session/"manifest.json").read_text(encoding="utf-8"))
    notes={k["note"]:k.get("midi") for k in manifest["keys"] if k["key_type"]=="white"}
    cfg=json.loads(Path(config_path).read_text(encoding="utf-8"))
    frozen=json.loads(FROZEN_CONFIG.read_text(encoding="utf-8"))
    detectors={"frozen":RuleDetector(notes,frozen),"fast":FastRuleDetector(notes,cfg)}
    events={name:[] for name in detectors}
    elapsed={name:0. for name in detectors}
    stamps,indices,read_spans=[],[],[]
    unknown={name:Counter() for name in detectors}
    db=_open_session(session)
    try:
        query="SELECT host_s,frame_meta,json_extract(analysis,'$.features') FROM frames ORDER BY frame_id"
        for stamp,raw_meta,payload in db.execute(query):
            features=json.loads(payload)
            if not features:
                continue
            meta=json.loads(raw_meta)
            stamps.append(stamp)
            if meta.get("depth_frame_index") is not None:
                indices.append(meta["depth_frame_index"])
            if meta.get("host_read_duration_ms") is not None:
                read_spans.append(meta["host_read_duration_ms"])
            for name,detector in detectors.items():
                start=time.perf_counter()
                events[name].extend(detector.update(stamp,features))
                elapsed[name]+=time.perf_counter()-start
                unknown[name].update(note for note,m in detector.machines.items() if m.state=="UNKNOWN")
    finally:
        db.close()
    refs=None
    if score and manifest.get("pitch_verified") and manifest.get("midi_anchor_channel") is not None:
        if audit_session(session)["midi"]["balanced_notes_in_capture"]:
            refs=[e for e in read_midi(session) if e.get("channel")==manifest["midi_anchor_channel"]
                  and e["kind"] in ("KEY_DOWN","KEY_UP")]
    report=dict(session_id=manifest["session_id"],source=manifest.get("source"),
                algorithm_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),config=cfg,
                frozen_config_sha256=hashlib.sha256(FROZEN_CONFIG.read_bytes()).hexdigest(),
                scope=("Development replay: this eight-pair pilot informed the candidate." if
                       manifest["session_id"]=="20261125-152622-221403" else
                       "Offline replay. Independence must be established from the collection and split records."),
                clock="Confirmation uses the observed host camera read midpoint at the deciding frame. First evidence is exposed separately. Ordinal comparisons can still pair a spurious event with a missed one. No shift or backdating is applied.",
                actual_live_dispatch_minus_midi_ms=None,
                actual_live_dispatch_status="No detector dispatch clock was recorded in these saved measurement features.",
                frames=len(stamps),capture_fps=(len(stamps)-1)/(stamps[-1]-stamps[0]) if len(stamps)>1 else None,
                performance_frame_interval_ms=_distribution(list(np.diff(stamps)*1000)),
                performance_host_read_span_ms=_distribution(read_spans),
                missing_device_indices_inside_performance=int(np.maximum(np.diff(indices)-1,0).sum()) if len(indices)>1 else None,
                scored=refs is not None,
                excluded_reference_edges_outside_white_keys=sum(e["note"] not in notes.values() for e in refs) if refs is not None else None)
    report["detectors"]={}
    for name,sequence in events.items():
        report["detectors"][name]=dict(
            events=[asdict(e) for e in sequence],
            unknown_frames={note:unknown[name][note] for note in notes},
            offline_rule_cpu_ms_per_frame=1000*elapsed[name]/len(stamps) if stamps else None,
            confirmation_after_first_evidence_ms=_distribution([1000*(e.timestamp_s-e.first_evidence_s) for e in sequence if e.first_evidence_s is not None]),
            scores=_audit_edges(sequence,refs,notes,cfg["event_tolerance_s"]) if refs is not None else None)
    return report


def main():
    parser=argparse.ArgumentParser(description="Compare white-key transitions to the frozen depth rule.")
    parser.add_argument("session",type=Path)
    parser.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--no-score",action="store_true")
    args=parser.parse_args()
    report=compare_session(args.session,args.config,score=not args.no_score)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,allow_nan=False,indent=2),encoding="utf-8")
    print(f"Replayed {report['frames']} performance frames; saved {args.output}")


if __name__=="__main__":
    main()
