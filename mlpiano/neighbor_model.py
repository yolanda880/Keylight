"""Experimental independent key-state forest with context from adjacent key surfaces."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import forest
from .rules import DEFAULT_CONFIG, Evidence, KeyMachine, compare_events
from .surfaces import WHITE
from .wide_training import _load, _model_hash, _save, _take, per_key


FORMAT = "notefall_neighbor_surface_v1"
MODEL_FILE = "neighbor_surface.json"
COLUMNS = list(forest.SURFACE) + [
    "own_front_median_mm", "own_back_median_mm", "front_minus_back_mm",
    "neighbor_count", "stronger_neighbor_mm", "own_minus_neighbor_mm",
    "neighbor_back_mm", "back_minus_neighbor_back_mm", "neighbor_recent_change_mm",
]


def _neighbors(lanes):
    by_lane = {lane: name for name, lane in lanes.items()}
    if len(by_lane) != len(lanes):
        raise ValueError("Each physical white-key lane must be unique")
    return {name: [by_lane[i] for i in (lane-1, lane+1) if i in by_lane] for name, lane in lanes.items()}


def _archive_lanes(take):
    return {name: 7*(pitch//12) + WHITE.index(pitch % 12) for name, pitch in take.notes.items()}


def _median(row, fields):
    values = sorted(row[f] for f in fields if row.get(f) is not None)
    if not values:
        return None
    m = len(values) // 2
    return (values[m] + values[(len(values)-1)//2]) * .5


def _difference(a, b):
    return a-b if a is not None and b is not None else None


def vectors(features, neighbors):
    front_fields = ("front_left_delta_mm", "front_right_delta_mm", "inner_left_delta_mm", "inner_right_delta_mm")
    support = {}
    for note in neighbors:
        row = features.get(note)
        if forest.observable(row, "B_surface"):
            support[note] = (row, _median(row, front_fields), _median(row, ("middle_delta_mm", "rear_delta_mm")))
    result = {}
    for note, (row, front, back) in support.items():
        local = [support[n] for n in neighbors[note] if n in support]
        neighbor = max(local, key=lambda v: v[0]["delta_mm"]) if local else ({}, None, None)
        z = neighbor[0].get("delta_mm")
        result[note] = [row.get(f) for f in forest.SURFACE] + [
            front, back, _difference(front, back), len(local), z, _difference(row["delta_mm"], z),
            neighbor[2], _difference(back, neighbor[2]), neighbor[0].get("delta_3frame_mm")]
    return result


def fit(takes):
    from sklearn import __version__
    from sklearn.ensemble import RandomForestClassifier
    rows, labels, weights = [], [], []
    census = Counter()
    for take in takes:
        neighbors = _neighbors(_archive_lanes(take))
        for stamp, _, features in take.frames:
            states = {n: take.contact.state(pitch, stamp) for n, pitch in take.notes.items()}
            for n, values in vectors(features, neighbors).items():
                if states[n] not in ("down", "up"):
                    continue
                down = states[n] == "down"
                adjacent_contact = any(states.get(other) == "down" for other in neighbors[n])
                # These labelled examples are rare in full-width captures. Train on both
                # adjacent chords and spillover on the unpressed neighbor of an active key.
                weights.append(5. if adjacent_contact else 1.)
                labels.append(int(down))
                rows.append(values)
                census[("down" if down else "up") + ("_adjacent_down" if adjacent_contact else "_other")] += 1
    if set(labels) != {0, 1}:
        raise ValueError("Both observable MIDI up and down training frames are needed")
    raw = np.asarray(rows, np.float32)
    fills = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0 for c in raw.T], np.float32)
    x = forest._prepare(raw, fills, "B_surface")
    params = dict(n_estimators=48, max_depth=7, min_samples_leaf=6, max_features=.7, n_jobs=1,
                  random_state=1729, class_weight="balanced_subsample")
    estimator = RandomForestClassifier(**params).fit(x, labels, sample_weight=weights)
    trees = []
    for base in estimator.estimators_:
        t = base.tree_
        counts = t.value[:, 0, :]
        probability = counts[:, 1] / counts.sum(axis=1)
        trees.append(dict(left=t.children_left.tolist(), right=t.children_right.tolist(),
                          feature=t.feature.tolist(), value=np.where(t.children_left < 0, probability, t.threshold).tolist()))
    sample = x[::max(1, len(x)//193)]
    error = float(np.abs(estimator.predict_proba(sample)[:, 1] - forest._tree_probabilities(trees, sample)).max())
    if error > 1e-9:
        raise ValueError(f"Export parity failed: {error}")
    return dict(format=FORMAT, columns=COLUMNS, medians=fills.tolist(), trees=trees, params=params, sklearn=__version__,
                event_config=_load(DEFAULT_CONFIG), p_down=forest.P_DOWN, p_up=forest.P_UP,
                importance=dict(zip(COLUMNS, estimator.feature_importances_.tolist())),
                training_counts=dict(census), export_probability_error=error,
                training_sources=[t.group for t in takes])


class NeighborDetector:
    """A neighbor is evidence, never a veto. Simultaneous white keys have independent states."""
    def __init__(self, model, lanes):
        if model["format"] != FORMAT or model["columns"] != COLUMNS or len(model["medians"]) != len(COLUMNS):
            raise ValueError("Incompatible adjacent-key model")
        self.model = model
        self.neighbors = _neighbors(lanes)
        self.fills = np.array(model["medians"], np.float32)
        self.machines = {n: KeyMachine(n, model["event_config"]) for n in lanes}

    @classmethod
    def load(cls, path, keys):
        return cls(_load(path), {k.note: k.lane for k in keys if k.key_type == "white"})

    def update(self, stamp, features):
        rows = vectors(features, self.neighbors)
        probabilities = {}
        if rows:
            x = forest._prepare(list(rows.values()), self.fills, "B_surface")
            probabilities = dict(zip(rows, forest._tree_probabilities(self.model["trees"], x)))
        events = []
        for n, machine in self.machines.items():
            p = probabilities.get(n)
            if p is None:
                evidence = Evidence("unknown")
            elif p >= self.model["p_down"]:
                evidence = Evidence("down", float(p))
            elif p <= self.model["p_up"]:
                evidence = Evidence("up", float(1-p))
            else:
                evidence = Evidence("neutral", float(max(p, 1-p)))
            events.extend(machine.update(stamp, evidence))
        return events


def evaluate(takes, model):
    rows = []
    for t in takes:
        engine = NeighborDetector(model, _archive_lanes(t))
        predictions = [e for stamp, _, feat in t.frames for e in engine.update(stamp, feat)]
        score = compare_events(predictions, t.reference, t.notes, model["event_config"]["event_tolerance_s"])
        rows.append(dict(take=t.describe(), scores=score))
    return dict(combined=forest._aggregate(rows), takes=rows)


def train(paths, output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose a fresh candidate directory")
    used = set()
    takes = [_take(p, "train", used) for p in paths]
    model = fit(takes)
    output.mkdir(parents=True, exist_ok=True)
    _save(output/MODEL_FILE, model)
    report = dict(status="fitted_frozen_before_validation", training_sources=[t.describe() for t in takes],
                  model_sha256=_model_hash(output/MODEL_FILE), inference_sha256=_model_hash(__file__),
                  selection="Strict improvement in mean event F1, with no increase in extra or missed presses on validation. A win requires a new independent test.",
                  finger_identity_evaluated=False)
    _save(output/"experiment.json", report)
    return report


def validate(path, output, prior_experiment):
    root = Path(output)
    report = _load(root/"experiment.json")
    if report["status"] != "fitted_frozen_before_validation" or _model_hash(root/MODEL_FILE) != report["model_sha256"] or _model_hash(__file__) != report["inference_sha256"]:
        raise ValueError("Validation requires an unscored frozen candidate")
    used = {t["source_session_id"] for t in report["training_sources"]}
    take = _take(path, "validation", used)
    # Re-score the original frozen rule on the validation archive itself.
    # The v1 combined report also contains an earlier test: never read that report here.
    from .fast_rules import DEFAULT_CONFIG as FAST_CONFIG
    baseline = forest.evaluate([take], None, _load(DEFAULT_CONFIG), fast_config=_load(FAST_CONFIG))
    b_surface = forest.evaluate([take], _load(Path(prior_experiment)/"B_surface.json"), _load(DEFAULT_CONFIG))
    candidate = evaluate([take], _load(root/MODEL_FILE))
    results = {}
    for name, run in (("fast_rule", baseline), ("B_surface", b_surface), ("neighbor", candidate)):
        results[name] = dict(combined=run["combined"], per_key=per_key(run, take.notes))
    best = max(("fast_rule", "B_surface"), key=lambda n: forest._selection_key(results[n]))
    cd = results["neighbor"]["combined"]["KEY_DOWN"]
    prior = results[best]["combined"]["KEY_DOWN"]
    wins = (forest._selection_key(results["neighbor"])[0] > forest._selection_key(results[best])[0] and
            cd["extra"] <= prior["extra"] and cd["missed"] <= prior["missed"])
    report.update(status="validation_complete", validation_session=take.describe(), results=results,
                  winner="neighbor" if wins else best, new_independent_test_needed=bool(wins))
    _save(root/"experiment.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    a = sub.add_parser("fit")
    a.add_argument("--train", type=Path, nargs="+", required=True)
    a.add_argument("--output", type=Path, required=True)
    v = sub.add_parser("validate")
    v.add_argument("--session", type=Path, required=True)
    v.add_argument("--experiment", type=Path, required=True)
    v.add_argument("--prior-experiment", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "fit":
        print(train(args.train, args.output)["status"])
    else:
        print(validate(args.session, args.experiment, args.prior_experiment)["winner"])
