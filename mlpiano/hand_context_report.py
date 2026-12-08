"""Score live presses conditioned on how many white keys had visible fingertips."""
import argparse
from bisect import bisect_left
from collections import Counter
import json
from pathlib import Path

from .archive import _open_session, read_midi
from .live_metrics import evaluate_live
from .rules import match_edges


def classify_hands(hands, white_notes):
    if not hands:
        return "no_hand_tracked"
    mapped = {finger.get("mapped_note") for hand in hands for finger in hand["fingers"]}
    count = len(mapped.intersection(white_notes))
    if count == 0:
        return "no_white_key_mapped"
    return "one_white_key_mapped" if count == 1 else "multiple_white_keys_mapped"


def nearest_context(time_s, stamps, groups):
    i = bisect_left(stamps, time_s)
    options = range(max(0, i-1), min(i+1, len(stamps)))
    if not options:
        return "no_nearby_frame"
    j = min(options, key=lambda index: abs(stamps[index] - time_s))
    return groups[j] if abs(stamps[j]-time_s) <= .08 else "no_nearby_frame"


def press_by_context(notes, camera_rows, reference, stamps, groups, tolerance):
    counts = {}
    def add(time_s, field):
        group = nearest_context(time_s, stamps, groups)
        counts.setdefault(group, Counter())[field] += 1
    for note, pitch in notes.items():
        predicted = sorted(e["dispatch_host_s"] for e in camera_rows
                           if e["key_id"] == note and e["event_type"] == "KEY_DOWN")
        actual = [e["timestamp_s"] for e in reference if e["note"] == pitch and e["kind"] == "KEY_DOWN"]
        pairs = match_edges(predicted, actual, tolerance)
        used_pred, used_ref = {i for i, _ in pairs}, {j for _, j in pairs}
        for j, stamp in enumerate(actual):
            add(stamp, "matched" if j in used_ref else "missed")
        for i, stamp in enumerate(predicted):
            if i not in used_pred:
                add(stamp, "extra")
    output = {}
    for group, row in counts.items():
        tp, fp, fn = row["matched"], row["extra"], row["missed"]
        output[group] = dict(matched=tp, extra=fp, missed=fn,
                             precision=tp/(tp+fp) if tp+fp else None,
                             recall=tp/(tp+fn) if tp+fn else None)
    return output


def report(session):
    session = Path(session)
    scored = evaluate_live(session)
    if not scored["scored"]:
        raise ValueError("Live and MIDI recording did not pass the completeness checks: " + str(scored["issues"]))
    manifest = json.loads((session/"manifest.json").read_text(encoding="utf-8"))
    notes = {k["note"]: k["midi"] for k in manifest["keys"] if k["key_type"] == "white"}
    rows = [json.loads(line) for line in (session/"live_events.jsonl").read_text(encoding="utf-8").splitlines()]
    events = [e for e in read_midi(session) if e.get("channel") == manifest["midi_anchor_channel"]
              and e["kind"] in ("KEY_DOWN", "KEY_UP")]
    db = _open_session(session)
    try:
        samples = [(s,classify_hands(json.loads(h), notes)) for s,h in db.execute(
            "SELECT host_s,json_extract(analysis,'$.hands') FROM frames "
            "WHERE json_extract(analysis,'$.phase') != 'baseline' ORDER BY frame_id")]
    finally:
        db.close()
    stamps, groups = zip(*samples)
    return dict(session_id=manifest["session_id"], split=manifest.get("split"), live_detector=scored["detector"],
                tolerance_s=scored["tolerance_s"], groups=press_by_context(notes,rows,events,stamps,groups,
                                                                            scored["tolerance_s"]),
                observed_frames=dict(Counter(groups)),
                scope="Same-note Python emission versus physical MIDI. Groups use fingertips located over "
                      "distinct white outlines in the nearest RGB observation within 80 ms. "
                      "This describes visible positioning; finger contact force and individual acting digit "
                      "were not independently labelled.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = report(args.session)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(result["groups"])
