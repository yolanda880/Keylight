"""Fit a shared key-surface model and score each visible pitch on separate performances."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from . import forest
from .archive import read_midi, replay
from .fast_rules import DEFAULT_CONFIG as FAST_CONFIG
from .forest_data import load_take
from .rules import DEFAULT_CONFIG, _metrics
from .surfaces import Baseline, SurfaceExtractor


MODEL = "B_surface.json"
SCHEMA = "notefall_visible_white_rf_v1"
EDGES = ("KEY_DOWN", "KEY_UP")


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _save(path, value):
    path = Path(path)
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _model_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _check_original_group(original, keys):
    whites = {k.note: k for k in keys if k.key_type == "white"}
    seed = [k for k in original if k["key_type"] == "white"]
    if len(whites) <= len(seed):
        raise ValueError("Full-width keyboard did not extend the original group")
    for old in seed:
        polygon = np.asarray(old["rgb_polygon"], np.float32)
        # Four front-strip corners, including the front of a stepped white key.
        point = polygon[[0, 1, 2, -1]].mean(axis=0)
        new = whites.get(old["note"])
        if new is None or cv2.pointPolygonTest(np.asarray(new.rgb_polygon, np.float32), tuple(map(float, point)), False) < 0:
            raise ValueError(f"The new {old['note']} does not cover its independently anchored original key")


def _take(path, role, previous, *, historical_validation=False):
    manifest = _load(Path(path) / "manifest.json")
    source = manifest.get("source_session_id") or manifest.get("original_session_id") or manifest["session_id"]
    if source in previous:
        raise ValueError(f"Duplicate original performance: {source}")
    take = load_take(path, role)
    previous.add(take.group)
    if take.manifest.get("geometry_scope") == "visible_white_keys":
        return take
    if role != "train" and not (role == "validation" and historical_validation):
        raise ValueError("Validation and test require a new full-width performance")
    # Reuse this recording's physically verified C and registration. Finding a
    # different central octave on the old image could corrupt every pitch label.
    from .wide_layout import locate_visible_keys
    take.frames.clear()
    take.notes.clear()
    empty = []
    extractor = None
    for frame in replay(path):
        phase = frame.analysis["phase"]
        if phase == "baseline":
            if extractor is not None:
                raise ValueError("Unexpected mid-performance baseline")
            empty.append(frame)
            continue
        if extractor is None:
            if len(empty) < 3:
                raise ValueError("Missing hands-free reference")
            baseline = Baseline.from_frames([f.depth_mm for f in empty])
            color = np.median([f.bgr for f in empty], axis=0).astype(np.uint8)
            depth = np.nan_to_num(baseline.median_mm).astype(np.uint16)
            keys, _ = locate_visible_keys(color, depth, manifest["setup_profile"], anchor_midi=manifest["anchor_midi"])
            _check_original_group(manifest["keys"], keys)
            take.notes = {k.note: k.midi for k in keys if k.key_type == "white"}
            extractor = SurfaceExtractor(keys, baseline)
            empty.clear()
        # The recorded full-image hand mask and original registered mm values
        # precede MIDI labeling. No future RGB/depth or synthesized key motion.
        features = extractor.measure(frame.depth_mm, frame.analysis["hand_mask"])
        take.frames.append((frame.timestamp_s, phase, features))
    take.reference = [e for e in read_midi(path) if e.get("channel") == manifest["midi_anchor_channel"]
                      and e["kind"] in EDGES and e["note"] in take.notes.values()]
    return take


def _coverage(takes):
    by_note = {}
    for take in takes:
        counts = Counter(e["note"] for e in take.reference if e["kind"] == "KEY_DOWN")
        for n, pitch in take.notes.items():
            by_note.setdefault(n, Counter()).update(contacts=counts[pitch], sessions=1)
        for stamp, _, features in take.frames:
            states = {n: take.contact.state(pitch, stamp) for n, pitch in take.notes.items()}
            pressed = any(s == "down" for s in states.values())
            for n, state in states.items():
                counts_n = by_note[n]
                row = features.get(n, {})
                if state not in ("down", "up"):
                    counts_n["excluded_boundary_frames"] += 1
                elif not forest.observable(row, "B_surface"):
                    counts_n["unobservable_" + state] += 1
                else:
                    counts_n["observable_" + state] += 1
                    if state == "up" and pressed:
                        counts_n["up_while_other_key_down"] += 1
                    if state == "up" and (row.get("occluded_fraction") or 0) >= .2:
                        counts_n["partly_occluded_up_frames"] += 1
    return {n: dict(c) for n, c in by_note.items()}


def wilson_low(success, total):
    """Two-sided 95% Wilson lower bound; contacts from one player can be correlated."""
    if not total:
        return None
    z = 1.959963984540054
    p = success / total
    return max(0., (p + z*z/(2*total) - z * math.sqrt(p*(1-p)/total + z*z/(4*total**2))) /
               (1 + z*z/total))


def per_key(evaluation, expected_notes, goal=.95):
    notes = set(expected_notes)
    for take in evaluation["takes"]:
        notes.update(take["scores"]["KEY_DOWN"]["per_key"])
    result = {}
    for note in sorted(notes):
        report = {}
        for kind in EDGES:
            tp = fp = fn = 0
            offsets = []
            for take in evaluation["takes"]:
                row = take["scores"][kind]["per_key"].get(note)
                if row is not None:
                    tp += row["matched"]
                    fp += len(row["extra_timestamps_s"])
                    fn += len(row["missed_timestamps_s"])
                    offsets.extend(row["offsets_ms"])
            stat = _metrics(tp, fp, fn, offsets)
            report[kind] = dict(**stat, reference_count=tp+fn, prediction_count=tp+fp,
                                precision_wilson_low=wilson_low(tp, tp+fp), recall_wilson_low=wilson_low(tp, tp+fn))
        d = report["KEY_DOWN"]
        if d["reference_count"] == 0:
            status = "no_positive_reference"
        elif min(d["precision"] or 0., d["recall"] or 0.) >= goal:
            status = "observed_goal_on_sample"
        else:
            status = "below_observed_goal"
        result[note] = dict(**report, pressed_key_status=status)
    return result


def _fit(paths, out):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Choose a new output directory to preserve the trained weights")
    used = set()
    takes = [_take(path, "train", used) for path in paths]
    cfg = _load(DEFAULT_CONFIG)
    model, stats = forest.fit(takes, "B_surface", cfg)
    if model is None:
        raise ValueError(f"No observable positive and negative training classes: {stats}")
    out.mkdir(parents=True, exist_ok=True)
    (out/MODEL).write_text(json.dumps(model, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    report = dict(format=SCHEMA, split={"train": [t.describe() for t in takes], "validation": [], "test": []},
                  fit=stats, training_coverage=_coverage(takes), model_sha256=_model_hash(out/MODEL),
                  inference_source_sha256=forest._source_hashes(),
                  fsm=cfg, fast_rule_config=_load(FAST_CONFIG), selected=None,
                  model_features="Only B_surface key depression, quartiles and recent change. Full-image camera masks remove hands.",
                  reference="Independent paired MIDI on the physically anchored channel. Training excludes +/-50 ms near edges.",
                  event_clock="Host timestamp of the camera frame confirming a transition; excludes dispatch and rendering.",
                  observed_press_goal=.95, finger_identity_evaluated=False,
                  selection_rule="Highest mean press/release event F1, then fewest extras, then prefer the deployed fast rule.",
                  test_interpretation="Per-key observed rates with support and Wilson bounds. One recording does not establish generalization.",
                  status="fitted_waiting_for_full_width_validation")
    _save(out/"experiment.json", report)
    return report


def _evaluate(paths, experiment, role):
    root = Path(experiment)
    report = _load(root/"experiment.json")
    if report["format"] != SCHEMA or _model_hash(root/MODEL) != report["model_sha256"]:
        raise ValueError("Experiment or frozen model does not match the training record")
    if report["inference_source_sha256"] != forest._source_hashes():
        raise ValueError("Inference source has changed; start a fresh model experiment")
    if report["split"][role] or (role == "test" and not report["selected"]):
        raise ValueError("Validation must precede a single held-out test")
    used = {take["source_session_id"] for split in report["split"].values() for take in split}
    takes = [_take(p, role, used) for p in paths]
    models = ["fast_rule", "B_surface"] if role == "validation" else [report["selected"]]
    details = {}
    expected = {n for take in takes for n in take.notes}
    if role == "test":
        expected.update(report["validation"][report["selected"]]["per_key"])
    for name in models:
        forest_model = _load(root/MODEL) if name == "B_surface" else None
        fast = report["fast_rule_config"] if name == "fast_rule" else None
        result = forest.evaluate(takes, forest_model, report["fsm"], fast_config=fast)
        grouped = per_key(result, expected, report["observed_press_goal"])
        details[name] = dict(combined=result["combined"], per_key=grouped,
                             unknown_frames={t["take"]["session_id"]: t["unknown_frames"] for t in result["takes"]},
                             per_take=[dict(take=t["take"], by_task=t["by_task"], cancellations=t["cancellations"])
                                       for t in result["takes"]],
                             all_keys_observed_press_goal=bool(grouped) and all(
                                 r["pressed_key_status"] == "observed_goal_on_sample" for r in grouped.values()))
    if role == "validation":
        report["selected"] = max(details, key=lambda n: forest._selection_key(details[n]))
    report["status"] = "validated_pending_independent_test" if role == "validation" else "independent_test_scored"
    report["split"][role] = [t.describe() for t in takes]
    report[role] = details
    _save(root/"experiment.json", report)
    return report


def historical_check(path, experiment, output):
    """Evaluate the trained RF on full images from an old five-key validation performance."""
    root = Path(experiment)
    fit = _load(root/"experiment.json")
    if _model_hash(root/MODEL) != fit["model_sha256"] or forest._source_hashes() != fit["inference_source_sha256"]:
        raise ValueError("Model or inference source differs from this experiment")
    if Path(output).exists():
        raise FileExistsError("Choose a fresh diagnostic report path")
    used = {s["source_session_id"] for s in fit["split"]["train"]}
    take = _take(path, "validation", used, historical_validation=True)
    evals = forest.evaluate([take], _load(root/MODEL), fit["fsm"])
    cols = per_key(evals, take.notes, fit["observed_press_goal"])
    only_up = [n for n, row in cols.items() if row["KEY_DOWN"]["reference_count"] == 0]
    info = dict(status="historical_validation_diagnostic_only", selected=None, model_sha256=fit["model_sha256"],
                description="Separate previous validation performance; central-key exercise. Outer keys with no presses can reveal false triggers only. Does not select the live detector or consume the full-width independent test.",
                recording=take.describe(), per_key=cols, quiet_only_pitches=only_up,
                extra_downs_on_quiet_only_pitches=sum(cols[n]["KEY_DOWN"]["extra"] for n in only_up),
                combined=evals["combined"])
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    _save(output, info)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    fit_parser = sub.add_parser("fit")
    fit_parser.add_argument("--train", nargs="+", type=Path, required=True)
    fit_parser.add_argument("--output", type=Path, required=True)
    for role in ("validation", "test"):
        command = sub.add_parser(role)
        command.add_argument("--experiment", type=Path, required=True)
        command.add_argument("--session", nargs="+", type=Path, required=True)
    old = sub.add_parser("historical-check")
    old.add_argument("--session", type=Path, required=True)
    old.add_argument("--experiment", type=Path, required=True)
    old.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.action == "fit":
        result = _fit(args.train, args.output)
    elif args.action == "historical-check":
        result = historical_check(args.session, args.experiment, args.output)
    else:
        result = _evaluate(args.session, args.experiment, args.action)
    print(result["status"], result["selected"])


if __name__ == "__main__":
    main()
