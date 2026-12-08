"""Score predeclared detector replays on the new full-key/chord hardware challenge."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path

from .fast_rules import FastRuleDetector
from .forest_data import load_take
from .neighbor_model import MODEL_FILE, NeighborDetector, _archive_lanes
from .rules import compare_events, match_edges
from .wide_candidate import ContextCandidate
from .wide_training import _load, _model_hash, _save, per_key


def _intervals(edges):
    """An unobserved/cancelled release cannot demonstrate a complete contact."""
    held, result = {}, {}
    for n, k, t in edges:
        if k == "KEY_DOWN":
            held[n] = t
        elif n in held and k in ("KEY_UP", "CANCEL"):
            onset = held.pop(n)
            if k == "KEY_UP":
                result[n, onset] = t
    return result


def chord_metrics(reference, predicted, *, min_overlap, max_gap, tolerance=.15):
    true_contacts, pred_contacts = _intervals(reference), _intervals(predicted)
    paired = {}
    for n in {n for n, _, _ in reference}:
        for kind in ("KEY_DOWN", "KEY_UP"):
            truth = sorted(t for note, k, t in reference if note == n and kind == k)
            pred = sorted(t for note, k, t in predicted if note == n and kind == k)
            for i, j in match_edges(pred, truth, tolerance):
                paired[n, kind, truth[j]] = pred[i]
    contacts = sorted((begin, end, n) for (n, begin), end in true_contacts.items())
    cases = []
    total_overlap = 0
    for i, (start, stop, first_note) in enumerate(contacts):
        for later, end, second_note in contacts[i+1:]:
            if later >= stop:
                break
            overlap = min(stop, end)-later
            if second_note == first_note or overlap <= 0:
                continue
            total_overlap += 1
            if later-start > max_gap or overlap < min_overlap:
                continue
            a = paired.get((first_note, "KEY_DOWN", start))
            b = paired.get((second_note, "KEY_DOWN", later))
            up_a = paired.get((first_note, "KEY_UP", stop))
            up_b = paired.get((second_note, "KEY_UP", end))
            pa, pb = pred_contacts.get((first_note, a)), pred_contacts.get((second_note, b))
            both = a is not None and b is not None
            observed_overlap = min(pa, pb)-max(a, b) if both and pa is not None and pb is not None else None
            complete = both and up_a is not None and up_b is not None and (pa, pb) == (up_a, up_b)
            cases.append(dict(notes=[first_note,second_note], midi_onsets_s=[start,later], midi_overlap_ms=1000*overlap,
                              matched_both_presses=both, matched_both_complete_cycles=complete,
                              camera_overlap_ms=max(0.,1000*observed_overlap) if observed_overlap is not None else None))
    return dict(any_positive_overlap_pairs=total_overlap, qualifying_pairs=len(cases),
                criteria=dict(min_overlap_s=min_overlap, max_onset_gap_s=max_gap),
                paired_both_presses=sum(c["matched_both_presses"] for c in cases),
                paired_both_complete_cycles=sum(c["matched_both_complete_cycles"] for c in cases),
                camera_intervals_overlap=sum((c["camera_overlap_ms"] or 0)>0 for c in cases),
                camera_overlap_at_least_reference_minimum=sum((c["camera_overlap_ms"] or 0)>=1000*min_overlap for c in cases),
                cases=cases)


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(session, neighbor_root, output, selection_path):
    session, neighbor_root, output = Path(session), Path(neighbor_root), Path(output)
    if output.exists():
        raise FileExistsError("A held-out comparison has already been exported to this path")
    manifest = _load(session/"manifest.json")
    if (manifest.get("protocol") != "visible_challenge_v1" or manifest.get("geometry_scope") != "visible_white_keys"
            or manifest.get("live_detector_mode") != "context_rule" or manifest.get("source") != "astra_pro_hardware"):
        raise ValueError("Expected a new Astra Pro full-width hardware challenge with the preselected context rule")
    frozen = _load(neighbor_root/"experiment.json")
    used = {s["source_session_id"] for s in frozen["training_sources"]}
    used.add(frozen["validation_session"]["source_session_id"])
    if manifest["source_session_id"] in used or frozen["status"] != "validation_complete":
        raise ValueError("The RF comparator needs a frozen validation result and a distinct test performance")
    if _model_hash(neighbor_root/MODEL_FILE) != frozen["model_sha256"] or _model_hash(Path(__file__).with_name("neighbor_model.py")) != frozen["inference_sha256"]:
        raise ValueError("Neighbor comparator source or weights changed after validation")
    project = Path(__file__).resolve().parents[1]
    fingerprints = manifest["live_detector_settings"]["source_sha256"]
    if any(_model_hash(project/file) != digest for file, digest in fingerprints.items()):
        raise ValueError("Primary detector changed since acquisition")
    selection = _load(selection_path)
    locked = datetime.fromisoformat(selection["frozen_at"])
    recorded = datetime.strptime(manifest["session_id"], "%Y%m%d-%H%M%S-%f").replace(tzinfo=locked.tzinfo)
    if locked >= recorded or selection["primary"] != manifest["live_detector_settings"]:
        raise ValueError("Live primary must match the selection made before the new test began")
    if selection["secondary"] != ["fast_rule","neighbor_forest"] or any(
            _model_hash(project/f) != h for f, h in selection["hashes"].items()):
        raise ValueError("Comparators or captured implementation differ from the preregistered selection")
    t = load_take(session, "test")
    if set(t.notes) != set(selection["expected_notes"]):
        raise ValueError("Test is missing one or more preregistered visible keys")
    modes = {"context_rule": ContextCandidate(t.notes), "fast_rule": FastRuleDetector(t.notes),
             "neighbor_forest": NeighborDetector(_load(neighbor_root/MODEL_FILE),_archive_lanes(t))}
    names = {p:n for n,p in t.notes.items()}
    truth = [(names[e["note"]], e["kind"], e["timestamp_s"]) for e in t.reference]
    live = [json.loads(line) for line in (session/"live_events.jsonl").read_text(encoding="utf-8").splitlines()]
    native = [(e["key_id"], e["event_type"], e["timestamp_s"]) for e in live]
    report = dict(recording=t.describe(), protocol=manifest["protocol"], primary="context_rule",
                  comparators=["fast_rule","neighbor_forest"], split="test", tolerance_s=.15,
                  clock="Host timestamp of camera frame confirming an edge. Live Python emission evaluated separately.",
                  labels="Paired MIDI events on the anchored physical channel. Cues never supply outcomes.",
                  source_files_sha256={f:_digest(session/f) for f in ("manifest.json","summary.json","frames.sqlite3","live_events.jsonl")},
                  detector_source_sha256={**fingerprints,"mlpiano/neighbor_model.py":frozen["inference_sha256"],
                                          "mlpiano/rules.py":_model_hash(project/"mlpiano/rules.py"),
                                          "mlpiano/forest.py":_model_hash(project/"mlpiano/forest.py")},
                  neighbor_model_sha256=frozen["model_sha256"], selection_sha256=_model_hash(selection_path),
                  selection_frozen_at=selection["frozen_at"], results={})
    for name, detector in modes.items():
        predicted = [e for stamp, _, feat in t.frames for e in detector.update(stamp, feat)]
        edges = [(e.key_id,e.event_type,e.timestamp_s) for e in predicted]
        if name == report["primary"] and edges != native:
            raise ValueError("Primary confirmation replay differs from the native live edge log")
        scores = compare_events(predicted,t.reference,t.notes,report["tolerance_s"])
        by_note = per_key({"takes":[{"scores":scores}]}, t.notes)
        report["results"][name] = dict(
            combined={k:{f:v for f,v in s.items() if f != "per_key"} for k,s in scores.items()},
            per_key=by_note, raw_edge_counts=dict(Counter(k for _,k,_ in edges)),
            overlap=chord_metrics(truth,edges,min_overlap=manifest["chord_min_overlap_s"],
                                  max_gap=manifest["chord_max_onset_gap_s"]),
            native_confirmation_log_equal=True if name == report["primary"] else None)
    output.parent.mkdir(parents=True, exist_ok=True)
    _save(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--neighbor-experiment", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    r = run(args.session, args.neighbor_experiment, args.output, args.selection)
    print(r["recording"]["source_session_id"], {n:s["combined"]["KEY_DOWN"]["matched"] for n,s in r["results"].items()})
