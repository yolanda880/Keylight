"""Causal attribution of already detected white-key presses to nearby fingertips."""
import argparse
from collections import Counter, deque
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .archive import _open_session, read_midi
from .rules import match_edges


# Distances are relative to the width of that key's measured white front.
HISTORY_S=.150
MAX_GAP_S=.090
HALO=.15
MIN_MARGIN=.15
MIN_HAND_SCORE=.65


@dataclass(frozen=True)
class Contact:
    margin: float
    nearby_rival: bool
    coherent_depth: bool


class FingerAttribution:
    """The caller supplies camera-only down edges and releases a digit on key up/cancel."""
    def __init__(self, keys):
        self.shapes={}
        for k in keys:
            if k.key_type=="white":
                poly=np.ascontiguousarray(k.rgb_polygon,dtype=np.float32)
                self.shapes[k.note]=(poly,max(1.,float(np.linalg.norm(poly[1]-poly[0]))))
        self.history=deque(maxlen=8)
        self.held={}
        self.reasons={}

    def update(self, stamp, hands, features):
        if self.history:
            gap=stamp-self.history[-1][0]
            if gap<=0:
                raise ValueError("Non-increasing hand observation timestamps")
            if gap>MAX_GAP_S:
                self.history.clear()
        while self.history and stamp-self.history[0][0]>HISTORY_S:
            self.history.popleft()
        by_note={n:{} for n in self.shapes}
        for hand in hands:
            side=hand.get("handedness")
            side=side if side in ("Left","Right") and hand.get("handedness_score",0.)>=MIN_HAND_SCORE else "Unknown"
            for finger in hand["fingers"]:
                identity=(hand["track_id"],side,finger["name"])
                pt=tuple(map(float,finger["rgb_xy"]))
                if not all(map(math.isfinite,pt)):
                    continue
                # A narrow tolerance around the measured seam absorbs some
                # landmark and skin-pad displacement. Persistently distant tips
                # and points well inside the neighboring key are excluded.
                for n,(poly,width) in self.shapes.items():
                    dist=cv2.pointPolygonTest(poly,pt,True)/width
                    if dist < -HALO:
                        continue
                    values=features.get(n) or {}
                    independent=finger.get("independent_delta_mm")
                    key_change=values.get("delta_3frame_mm")
                    coherent=bool(values.get("reliable") and key_change is not None and key_change>=2.
                        and finger.get("reliability",0.)>=.60 and finger.get("depth_mm") is not None
                        and independent is not None and independent>=2.)
                    rival=(finger.get("mapped_note") is not None and finger["mapped_note"]!=n
                           and (finger.get("key_edge_margin") or 0.)>.10)
                    by_note[n][identity]=Contact(float(dist),rival,coherent)
        self.history.append((stamp,by_note))

    def _candidate(self,note):
        if len(self.history)<2 or note not in self.shapes:
            return None,"Insufficient hand history"
        current=self.history[-1][1][note]
        recent=[h[note] for _,h in list(self.history)[-4:]]
        ranked=[]
        for identity,c in current.items():
            observations=[h[identity] for h in recent if identity in h]
            if identity not in recent[-2] or len(observations)<min(3,len(recent)) or c.nearby_rival:
                continue
            margins=[v.margin for v in observations]
            if any(v.nearby_rival for v in observations[-2:]):
                continue
            # Require a recent point on or very close to this surface. A tip
            # beside the keyboard for the whole window cannot acquire a note.
            if max(margins)<-.025:
                continue
            median=float(np.median(margins))
            if median<-.085:
                continue
            score=.5*(median+c.margin)+(.035 if c.coherent_depth else 0.)
            ranked.append((score,identity))
        if not ranked:
            return None,"No persistent fingertip on this white key"
        ranked.sort(reverse=True,key=lambda item:item[0])
        score,identity=ranked[0]
        if identity[1]=="Unknown":
            return None,"Uncertain hand identity"
        for other,rival in current.items():
            if other==identity or rival.nearby_rival:
                continue
            if other[0]!=identity[0] and rival.margin>=-.06:
                return None,"Overlapping hands"
            if rival.margin>=.02 and any(other in h and h[other].margin>=0 for h in recent[:-1]):
                return None,"Two fingertips occupy this key"
            if score-rival.margin<MIN_MARGIN:
                return None,"Competing fingertip near the same edge"
        if len(ranked)>1 and score-ranked[1][0]<MIN_MARGIN:
            return None,"Ambiguous fingertip history"
        return identity,"Unique persistent fingertip near measured surface"

    def release(self,note):
        self.held.pop(note,None)

    def assign_downs(self,notes):
        notes=list(dict.fromkeys(notes))
        proposed={n:self._candidate(n) for n in notes}
        # Use anatomical identities for contention even if a short tracking
        # dropout assigned the same physical hand a new track ID.
        proposed_digits=Counter(identity[1:] for identity,_ in proposed.values() if identity)
        reserved={identity[1:] for identity in self.held.values() if identity}
        result={}
        for note,(identity,why) in proposed.items():
            if identity and (identity[1:] in reserved or proposed_digits[identity[1:]]>1):
                identity,why=None,"Same digit proposed for simultaneous or held keys"
            self.held[note]=identity
            self.reasons[note]=why
            result[note]=" ".join(identity[1:]) if identity else None
        return result


def replay_downs(session):
    from types import SimpleNamespace
    session=Path(session)
    manifest=json.loads((session/"manifest.json").read_text(encoding="utf-8"))
    tracker=FingerAttribution([SimpleNamespace(**k) for k in manifest["keys"]])
    logged=[json.loads(s) for s in (session/"live_events.jsonl").read_text(encoding="utf-8").splitlines()]
    events={}
    for e in logged:
        events.setdefault(e["timestamp_s"],[]).append(e)
    db=_open_session(session)
    predictions=[]
    try:
        for stamp,raw in db.execute("SELECT host_s,analysis FROM frames ORDER BY frame_id"):
            info=json.loads(raw)
            if info["phase"]=="baseline":
                continue
            tracker.update(stamp,info["hands"],info["features"])
            pending=events.get(stamp,[])
            for e in pending:
                if e["event_type"] in ("KEY_UP","CANCEL"):
                    tracker.release(e["key_id"])
            down=[e for e in pending if e["event_type"]=="KEY_DOWN"]
            assigned=tracker.assign_downs(e["key_id"] for e in down)
            predictions.extend(dict(note=e["key_id"],timestamp_s=stamp,previous=e.get("finger_candidate"),
                                    candidate=assigned[e["key_id"]],reason=tracker.reasons[e["key_id"]]) for e in down)
    finally:
        db.close()
    return predictions


def compare_review(session,reference):
    session=Path(session)
    manifest=json.loads((session/"manifest.json").read_text(encoding="utf-8"))
    review=json.loads(Path(reference).read_text(encoding="utf-8"))
    if review["session_id"]!=manifest["session_id"]:
        raise ValueError("Finger reference and recording differ")
    predictions=replay_downs(session)
    midi=[e for e in read_midi(session) if e.get("channel")==manifest["midi_anchor_channel"] and e.get("kind")=="KEY_DOWN"]
    joined={}
    for key in manifest["keys"]:
        if key["key_type"]!="white":
            continue
        actual=[e["timestamp_s"] for e in midi if e["note"]==key["midi"]]
        predicted=[e for e in predictions if e["note"]==key["note"]]
        for i,j in match_edges([e["timestamp_s"] for e in predicted],actual,.15):
            joined[key["note"],actual[j]]=predicted[i]
    cases=[]
    for a in review["cases"]:
        p=joined.get((a["note"],a["midi_timestamp_s"]))
        cases.append(dict(note=a["note"],midi_timestamp_s=a["midi_timestamp_s"],manual=a["manual_rgb_candidate"],
                          camera_down_matched=p is not None,previous=p["previous"] if p else None,
                          candidate=p["candidate"] if p else None,reason=p["reason"] if p else "No matching camera down"))
    manual=[c for c in cases if c["manual"] is not None and c["camera_down_matched"]]
    return dict(session_id=manifest["session_id"],split=manifest.get("split"),
                attribution_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                annotation_sha256=hashlib.sha256(Path(reference).read_bytes()).hexdigest(),
                scope="Positional finger attribution, conditional on a matched camera key down. Unknown manual fingers excluded. Replayed camera observations only; MIDI joins reviewed edges for evaluation.",
                manual_label_and_key_match=len(manual),
                comparison={field:dict(correct=sum(c[field]==c["manual"] for c in manual),
                                       wrong=sum(c[field] is not None and c[field]!=c["manual"] for c in manual),
                                       unknown=sum(c[field] is None for c in manual)) for field in ("previous","candidate")},
                all_logged_downs=len(predictions),candidate_given=sum(p["candidate"] is not None for p in predictions),
                previous_given=sum(p["previous"] is not None for p in predictions),cases=cases)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session",type=Path)
    parser.add_argument("--reference",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    report=compare_review(args.session,args.reference)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,allow_nan=False,indent=2),encoding="utf-8")
    print(report["comparison"])
