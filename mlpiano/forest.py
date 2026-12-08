"""Whole-session white-key RF comparison and data-only live inference."""
import argparse
from bisect import bisect_right
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .rules import DEFAULT_CONFIG, Evidence, KeyMachine, RuleDetector, _metrics, compare_events, match_edges


REGIONS = ("front_left", "front_right", "inner_left", "inner_right", "middle", "rear")
FINGER = ("finger_relative_palm_mm", "finger_relative_palm_delta_mm", "finger_delta_mm",
          "finger_independent_delta_mm", "hand_common_delta_mm")
SURFACE = ("delta_mm", "delta_3frame_mm", "delta_5frame_mm", "regional_spread_mm") + tuple(
    f"{region}_{stat}_mm" for region in REGIONS for stat in ("delta", "q25", "q75"))
RELIABILITY = ("noise_mm", "usable_regions", "valid_fraction", "visible_fraction", "occluded_fraction",
               "reliable", "finger_reliability", "finger_valid_fraction", "finger_depth_available",
               "candidate_finger_count", "mapped_finger_count", "ambiguous_finger_assignment",
               "finger_key_edge_margin") + tuple(f"{r}_{metric}_fraction" for r in REGIONS
                                                  for metric in ("visible", "occluded"))
VARIANTS = {
    "A_finger": FINGER,
    "B_surface": SURFACE,
    "C_fusion": FINGER + SURFACE + ("finger_key_cochange_mm",),
    "D_reliability": FINGER + SURFACE + ("finger_key_cochange_mm",) + RELIABILITY,
}
FORMAT = "notefall_rf_v1"
# Fixed before reading independent validation/test takes. The RF estimates
# a vote fraction; the thresholds implement hysteresis, not calibration.
P_DOWN, P_UP = .65, .35


def observable(row, variant):
    if not row:
        return False
    finger = (row.get("finger_depth_available") and (row.get("finger_reliability") or 0) > 0 and
              not row.get("ambiguous_finger_assignment") and any(row.get(k) is not None for k in FINGER[:-1]))
    surface = (row.get("reliable") and row.get("delta_mm") is not None and
               (row.get("usable_regions") or 0) >= 2 and (row.get("visible_fraction") or 0) >= .14)
    if variant == "A_finger":
        return bool(finger)
    if variant == "B_surface":
        return bool(surface)
    return bool(finger or surface)


def _raw_vector(row, variant):
    return [row.get(field) for field in VARIANTS[variant]]


def _columns(variant):
    fields = list(VARIANTS[variant])
    if variant == "D_reliability":
        return fields + ["missing__" + name for name in fields]
    return fields


def _prepare(raw, medians, variant):
    a = np.asarray(raw, dtype=np.float32)
    missing = ~np.isfinite(a)
    x = np.where(missing, medians, a).astype(np.float32)
    return np.concatenate((x, missing.astype(np.float32)), axis=-1) if variant == "D_reliability" else x


def _dataset(takes, variant):
    raw, target = [], []
    skipped = Counter()
    for take in takes:
        for stamp, _, features in take.frames:
            for name, pitch in take.notes.items():
                state = take.contact.state(pitch, stamp)
                if state not in ("up", "down"):
                    skipped["edge_guard_or_no_label"] += 1
                elif not observable(features.get(name), variant):
                    skipped["missing_observations"] += 1
                else:
                    raw.append(_raw_vector(features[name], variant))
                    target.append(int(state == "down"))
    return np.asarray(raw, np.float32), np.asarray(target, np.int32), dict(skipped)


def fit(takes, variant, machine_config):
    from sklearn import __version__ as sklearn_version
    from sklearn.ensemble import RandomForestClassifier
    raw, target, skipped = _dataset(takes, variant)
    classes, count = np.unique(target, return_counts=True)
    if classes.tolist() != [0, 1]:
        return None, {"status":"insufficient_training_classes", "up":int((target == 0).sum()),
                      "down":int(target.sum()), "skipped":skipped}
    # Fit per-column fills exclusively on training takes. An entirely absent
    # column is zero-filled and remains explicitly missing in variant D.
    medians = np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0
                        for col in raw.T], dtype=np.float32)
    x = _prepare(raw, medians, variant)
    params = dict(n_estimators=32, max_depth=5, min_samples_leaf=4, max_features="sqrt",
                  bootstrap=True, class_weight="balanced_subsample", random_state=1729, n_jobs=1)
    forest = RandomForestClassifier(**params).fit(x, target)
    trees = []
    for estimator in forest.estimators_:
        t = estimator.tree_
        counts = t.value[:, 0, :]
        prob = np.divide(counts[:, 1], counts.sum(axis=1), out=np.zeros(len(counts)), where=counts.sum(axis=1)>0)
        trees.append(dict(left=t.children_left.tolist(), right=t.children_right.tolist(),
                          feature=t.feature.tolist(), value=np.where(t.children_left < 0, prob, t.threshold).tolist()))
    model = dict(format=FORMAT, variant=variant, columns=_columns(variant), medians=medians.tolist(),
                 estimator="RandomForestClassifier", sklearn_version=sklearn_version,
                 forest_params=params, event_config=machine_config, p_down=P_DOWN, p_up=P_UP, trees=trees,
                 importance=dict(zip(_columns(variant), forest.feature_importances_.tolist())),
                 training_source_sessions=[take.group for take in takes])
    # JSON prediction must traverse the same splits as the trainer. Sample
    # actual training features for serialization parity, not model assessment.
    step = max(1, len(x)//97)
    parity = np.max(np.abs(forest.predict_proba(x[::step])[:, 1] - _tree_probabilities(trees, x[::step])))
    if parity > 1e-9:
        raise ValueError(f"RF serialization parity error: {parity}")
    return model, dict(status="fitted", up=int(count[0]), down=int(count[1]), skipped=skipped,
                       max_export_probability_error=float(parity))


def _tree_probabilities(trees, vectors):
    # Five keys per camera frame. Scalar traversal avoids allocating a
    # sklearn matrix for each tree. Only JSON numeric arrays are executed.
    probabilities = []
    for row in vectors:
        total = 0.
        for tree in trees:
            left, right, feature, value = tree["left"], tree["right"], tree["feature"], tree["value"]
            node = 0
            while left[node] >= 0:
                node = left[node] if row[feature[node]] <= value[node] else right[node]
            total += value[node]
        probabilities.append(total / len(trees))
    return np.asarray(probabilities)


class ForestDetector:
    """One probability per observable key, independent machines for chords and releases."""

    def __init__(self, model, white_note_ids):
        self.model = model
        self.variant = model["variant"]
        if (model.get("format") != FORMAT or self.variant not in VARIANTS or not model["trees"] or
                model["columns"] != _columns(self.variant) or len(model["medians"]) != len(VARIANTS[self.variant])):
            raise ValueError("Incompatible white-key feature schema or RF model")
        self.medians = np.asarray(model["medians"], dtype=np.float32)
        self.machines = {note: KeyMachine(note, model["event_config"]) for note in white_note_ids}
        self.probabilities = dict.fromkeys(self.machines)

    @classmethod
    def load(cls, path, white_note_ids):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), white_note_ids)

    def update(self, timestamp_s, features):
        notes = [n for n in self.machines if observable(features.get(n), self.variant)]
        self.probabilities = dict.fromkeys(self.machines)
        if notes:
            x = _prepare([_raw_vector(features[n], self.variant) for n in notes], self.medians, self.variant)
            self.probabilities.update(zip(notes, _tree_probabilities(self.model["trees"], x).tolist()))
        out = []
        for note, machine in self.machines.items():
            p = self.probabilities[note]
            ev = Evidence("unknown")
            if p is not None:
                if p >= self.model["p_down"]:
                    ev = Evidence("down", p)
                elif p <= self.model["p_up"]:
                    ev = Evidence("up", 1-p)
                else:
                    ev = Evidence("neutral", max(p, 1-p))
            out.extend(machine.update(timestamp_s, ev))
        return out


def _aggregate(per_take):
    summary = {}
    for kind in ("KEY_DOWN","KEY_UP"):
        groups = [take["scores"][kind] for take in per_take]
        offsets = [dt for g in groups for part in g["per_key"].values() for dt in part["offsets_ms"]]
        summary[kind] = _metrics(sum(g["matched"] for g in groups), sum(g["extra"] for g in groups),
                                 sum(g["missed"] for g in groups), offsets)
    return summary


def _scenario_scores(take, events, tolerance):
    """Matched pairs belong to the reference onset's task, extras to their own observed task."""
    phases = [phase for _, phase, _ in take.frames]
    times = [stamp for stamp, _, _ in take.frames]
    first_in_phase = lambda stamp: phases[max(0, bisect_right(times, stamp)-1)]
    bins = {phase:{kind: [0, 0, []] for kind in ("KEY_DOWN", "KEY_UP")} for phase in dict.fromkeys(phases)}
    duplicates = 0
    for name, pitch in take.notes.items():
        releases = sorted(e["timestamp_s"] for e in take.reference if e["note"] == pitch and e["kind"] == "KEY_UP")
        for kind in ("KEY_DOWN", "KEY_UP"):
            pred = [e.timestamp_s for e in events if e.key_id == name and e.event_type == kind]
            ref = [e["timestamp_s"] for e in take.reference if e["note"] == pitch and e["kind"] == kind]
            matched = match_edges(pred, ref, tolerance)
            used = {i for i, _ in matched}
            found = {j for _, j in matched}
            for i, j in matched:
                bins[first_in_phase(ref[j])][kind][2].append(1000*(pred[i]-ref[j]))
            for j, stamp in enumerate(ref):
                if j not in found:
                    bins[first_in_phase(stamp)][kind][1] += 1
            for i, stamp in enumerate(pred):
                if i not in used:
                    bins[first_in_phase(stamp)][kind][0] += 1
                    if kind == "KEY_DOWN":
                        duplicates += any(pred[m] <= stamp and ref[j] <= stamp < releases[j] for m,j in matched)
    return {phase:{kind:_metrics(len(dt),fp,fn,dt) for kind,(fp,fn,dt) in kinds.items()}
            for phase,kinds in bins.items()}, duplicates


def evaluate(takes, model, config, *, fast_config=None):
    from .fast_rules import FastRuleDetector
    reports = []
    for take in takes:
        if fast_config is not None:
            detector = FastRuleDetector(take.notes, fast_config)
        elif model is not None:
            detector = ForestDetector(model, take.notes)
        else:
            detector = RuleDetector(take.notes, config)
        events, unknown = [], Counter()
        start = time.perf_counter()
        for stamp, _, features in take.frames:
            events.extend(detector.update(stamp, features))
            unknown.update(n for n, machine in detector.machines.items() if machine.state == "UNKNOWN")
        elapsed = time.perf_counter() - start
        scores = compare_events(events, take.reference, take.notes, config["event_tolerance_s"])
        by_task, repeats = _scenario_scores(take, events, config["event_tolerance_s"])
        reports.append(dict(take=take.describe(), scores=scores, by_task=by_task, unknown_frames=dict(unknown),
                            extra_down_after_match_while_reference_held=repeats,
                            cancellations=sum(e.event_type == "CANCEL" for e in events),
                            emitted=[e.__dict__ for e in events], cpu_ms_per_frame=1000*elapsed/len(take.frames)))
    return dict(takes=reports, combined=_aggregate(reports))


def _selection_key(comparison):
    rows = comparison["combined"].values()
    f1 = sum((edge["f1"] or 0.) for edge in rows)/2
    extra = sum(edge["extra"] for edge in rows)
    return f1, -extra


def _source_hashes():
    directory = Path(__file__).parent
    return {name:hashlib.sha256((directory/name).read_bytes()).hexdigest() for name in
            ["forest.py","forest_data.py","fast_rules.py","rules.py"]}


def _frozen_model(folder,report,name):
    if name not in VARIANTS:
        return None
    raw = (folder/(name+".json")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != report["fit"][name]["file_sha256"]:
        raise ValueError("RF artifact has changed since fitting")
    return json.loads(raw)


def _load_experiment(folder):
    report = json.loads((folder/"experiment.json").read_text(encoding="utf-8"))
    if report["pipeline_source_sha256"] != _source_hashes():
        raise ValueError("Pipeline changed since fitting; create a new experiment for the revised pipeline")
    return report


def _disjoint(takes,report,roles):
    used = {d["source_session_id"] for role in roles for d in report["split"][role]}
    if any(t.group in used for t in takes):
        raise ValueError("New split shares its source with fitted or validation data")


def validate_frozen(experiment, validation_paths):
    from .forest_data import split_takes
    folder = Path(experiment)
    report = _load_experiment(folder)
    if report["validation"] is not None or not validation_paths:
        raise ValueError("Supply a new preassigned validation take for an experiment without a selected detector")
    takes = split_takes({"validation":validation_paths})["validation"]
    _disjoint(takes,report,("train",))
    results = {}
    candidates = ["rule","fast_rule"] + [k for k,v in report["fit"].items() if v["status"]=="fitted"]
    for name in candidates:
        results[name] = evaluate(takes,_frozen_model(folder,report,name),report["fsm"],
                                 fast_config=report["fast_rule_config"] if name=="fast_rule" else None)
    report["validation"] = results
    report["split"]["validation"] = [t.describe() for t in takes]
    report["selection_rule"] = "Highest mean down/up event F1, then fewest extras, then baseline/variant order."
    report["selected"] = max(results,key=lambda name:_selection_key(results[name]))
    report["status"] = "validation_only"
    _save_report(folder,report)
    return report


def test_frozen(experiment, test_paths):
    """Open the test archive only after the validation winner and fitted weights were fixed."""
    from .forest_data import split_takes
    folder = Path(experiment)
    report = _load_experiment(folder)
    if not report["selected"] or not test_paths:
        raise ValueError("Freeze a validation winner and supply a preassigned independent test session")
    if report["independent_test"] is not None:
        raise ValueError("An independent test is already recorded for this experiment")
    heldout = split_takes({"test":test_paths})["test"]
    _disjoint(heldout,report,("train","validation"))
    best = report["selected"]
    model = _frozen_model(folder,report,best)
    report["independent_test"] = evaluate(heldout,model,report["fsm"],
                                          fast_config=report["fast_rule_config"] if best=="fast_rule" else None)
    report["status"] = "independent_session_evaluation"
    report["split"]["test"] = [t.describe() for t in heldout]
    _save_report(folder, report)
    return report


def _save_report(directory, report):
    tmp = directory/"experiment.pending"
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(directory/"experiment.json")


def train_experiment(train_paths, validation_paths, test_paths, output):
    from .forest_data import split_takes
    from .fast_rules import DEFAULT_CONFIG as FAST_CONFIG
    if not train_paths or (test_paths and not validation_paths):
        raise ValueError("Supply training sessions and a separate validation set before testing")
    split = split_takes(dict(train=train_paths,validation=[],test=[]))
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new model output directory to preserve the previous fit")
    output.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    fast_config = json.loads(FAST_CONFIG.read_text(encoding="utf-8"))
    stats = {}
    for variant in VARIANTS:
        model, stats[variant] = fit(split["train"], variant, cfg)
        if model:
            file = output/(variant+".json")
            file.write_text(json.dumps(model,separators=(",",":"),allow_nan=False),encoding="utf-8")
            stats[variant]["file_sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
    report = dict(format=FORMAT, split={role:[take.describe() for take in takes] for role,takes in split.items()},
                  ground_truth="Audited host-timestamped MIDI reference only. Training excludes +/-50 ms around edges.",
                  input="Causal camera features only, shared across pitches. Each observed white key outputs its own probability.",
                  timing="Confirmation-frame host timestamp minus MIDI callback host timestamp; same-note, same-edge matching.",
                  pipeline_source_sha256=_source_hashes(), fsm=cfg, fast_rule_config=fast_config,
                  fit=stats, validation=None, selected=None, independent_test=None)
    report["status"] = "training_only_no_holdout"
    _save_report(output,report)
    if validation_paths:
        report = validate_frozen(output,validation_paths)
    return test_frozen(output, test_paths) if test_paths else report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers=parser.add_subparsers(dest="command",required=True)
    train=subparsers.add_parser("train",help="Fit and compare whole-session detector variants")
    train.add_argument("--train", type=Path, nargs="+", required=True)
    train.add_argument("--validation", type=Path, nargs="+", default=[])
    train.add_argument("--test", type=Path, nargs="+", default=[])
    train.add_argument("--output", type=Path, required=True)
    val=subparsers.add_parser("validate",help="Select among frozen models on a new validation session")
    val.add_argument("--experiment",type=Path,required=True)
    val.add_argument("--validation",type=Path,nargs="+",required=True)
    test=subparsers.add_parser("test",help="Evaluate an already selected detector on a new held-out session")
    test.add_argument("--experiment",type=Path,required=True)
    test.add_argument("--test",type=Path,nargs="+",required=True)
    args = parser.parse_args()
    if args.command=="train":
        report=train_experiment(args.train,args.validation,args.test,args.output)
    elif args.command=="validate":
        report=validate_frozen(args.experiment,args.validation)
    else:
        report=test_frozen(args.experiment,args.test)
    print(f"{report['status']}. Selected: {report['selected']}.")


if __name__ == "__main__":
    main()
