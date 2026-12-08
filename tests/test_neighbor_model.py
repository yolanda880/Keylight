import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mlpiano.neighbor_model import COLUMNS, FORMAT, NeighborDetector, _neighbors, vectors, train
from mlpiano.rules import DEFAULT_CONFIG
from tests.test_forest import archive, key_features


class NeighborModelTest(unittest.TestCase):
    def test_missing_neighbor_gap_and_causal_context(self):
        lanes = {"A": 1, "B": 2, "D": 4}
        context = _neighbors(lanes)
        row = vectors({"A": key_features(False), "B": key_features(True), "D": key_features(True)}, context)
        self.assertEqual(context["D"], [])
        self.assertEqual(row["A"][COLUMNS.index("stronger_neighbor_mm")], 6.)
        self.assertEqual(row["A"][COLUMNS.index("own_minus_neighbor_mm")], -6.)
        self.assertIsNone(row["D"][COLUMNS.index("stronger_neighbor_mm")])
        self.assertNotIn("B", vectors({"A": key_features(False), "B": {}}, context))

    def test_adjacent_chord_companions_are_independent(self):
        model = dict(format=FORMAT, columns=COLUMNS, medians=[0.] * len(COLUMNS),
                     event_config=json.loads(DEFAULT_CONFIG.read_text()), p_down=.65, p_up=.35,
                     trees=[dict(left=[1,-1,-1], right=[2,-1,-1], feature=[0,-2,-2], value=[3.,0.,1.])])
        engine = NeighborDetector(model, {"D4": 1, "E4": 2})
        both = {n: key_features(True) for n in engine.machines}
        self.assertFalse(engine.update(2., both))
        self.assertEqual({e.key_id for e in engine.update(2.04, both)}, {"D4", "E4"})
        engine.update(2.08, {"D4": key_features(True), "E4": key_features(False)})
        edges = engine.update(2.12, {"D4": key_features(True), "E4": key_features(False)})
        self.assertEqual([(e.key_id, e.event_type) for e in edges], [("E4", "KEY_UP")])
        self.assertEqual([(e.key_id, e.event_type) for e in engine.update(2.7,{})],[("D4","CANCEL")])

    def test_train_and_export_keep_original_session_ids(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root/"data"
            archive(raw, "train")
            meta = raw/"manifest.json"
            meta.write_text(json.dumps(dict(json.loads(meta.read_text()), geometry_scope="visible_white_keys")))
            result = train([raw],root/"model")
            model = json.loads((root/"model/neighbor_surface.json").read_text())
            self.assertEqual(result["status"], "fitted_frozen_before_validation")
            self.assertEqual(model["training_sources"], ["data"])
            self.assertGreater(model["training_counts"]["down_adjacent_down"], 0)
            self.assertLess(model["export_probability_error"], 1e-9)
