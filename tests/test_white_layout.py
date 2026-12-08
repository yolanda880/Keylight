import copy
from dataclasses import replace
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from mlpiano.surfaces import calibrate_layout, load_keys, _apply_residual
from mlpiano.white_layout import (adjustment_result, apply_adjustments, default_adjustments,
                                  read_adjustments, same_measured_group, save_adjustments, settings_match)


class WhiteLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(Path(__file__).parent/"fixtures"/"komplete_dark_empty.npz") as f:
            cls.rgb, depth = f["bgr"],f["depth_mm"]
        cls.profile = calibrate_layout(cls.rgb,depth)
        cls.keys = load_keys(cls.rgb,profile=cls.profile)
        cls.original = [k for k in cls.keys if k.key_type=="white"]

    def test_vertical_extension_change_regions_not_notches_or_note_mapping(self):
        edits={str(k.lane):{"top":0,"bottom":0} for k in self.original}
        edits["2"]={"top":7.,"bottom":-4.}
        adjusted, applied=adjustment_result(self.keys,edits,self.profile)
        self.assertEqual([k.note for k in adjusted],["W1","W2","W3","W4","W5"])
        original, current=self.original[1],adjusted[1]
        self.assertEqual(applied["2"],edits["2"])
        np.testing.assert_array_equal(current.rgb_polygon[:,0],original.rgb_polygon[:,0])
        np.testing.assert_array_equal(current.rgb_polygon[[2,3,6,7]],original.rgb_polygon[[2,3,6,7]])
        np.testing.assert_allclose(current.rgb_polygon[[0,1],1],original.rgb_polygon[[0,1],1]-7.)
        np.testing.assert_allclose(current.rgb_polygon[[4,5],1],original.rgb_polygon[[4,5],1]-4.)
        np.testing.assert_allclose(current.depth_polygon,_apply_residual(current.rgb_polygon,self.profile["registration"]))
        for name,r in current.regions.items():
            self.assertFalse(np.allclose(r,original.regions[name]))
            for point in r:
                self.assertGreaterEqual(cv2.pointPolygonTest(current.depth_polygon,tuple(point),True),-.02)
        np.testing.assert_allclose(self.original[2].rgb_polygon,adjusted[2].rgb_polygon)

    def test_large_and_invalid_values_clamped_and_black_only_limits_new_extension(self):
        edits=default_adjustments(self.keys)
        edits["1"]={"top":1000.,"bottom":1000.}
        key=self.original[0]
        x,y=key.rgb_polygon[[4,5]].mean(axis=0)
        blocker=replace(key,key_type="black",rgb_polygon=np.float32([[x-10,y+4],[x+10,y+4],
                                                                    [x+10,y+16],[x-10,y+16]]))
        _,eff=adjustment_result([*self.keys,blocker],edits,self.profile)
        self.assertGreater(eff["1"]["top"],2.)
        self.assertLessEqual(eff["1"]["top"],18.)
        self.assertGreater(eff["1"]["bottom"],3.8)
        self.assertLess(eff["1"]["bottom"],4.2)
        with self.assertRaises(ValueError):
            adjustment_result(self.keys,{"1":{"top":np.nan,"bottom":0}},self.profile)
        fronts=load_keys(profile=self.profile)
        self.assertTrue(all(len(k.rgb_polygon)==4 for k in apply_adjustments(fronts,default_adjustments(fronts),self.profile)))

    def test_atomic_roundtrip_for_physical_lane_and_reject_remounted_keyboard(self):
        edits=default_adjustments(self.keys)
        edits["4"]={"top":4.,"bottom":-5.}
        physical=load_keys(self.rgb,anchor_midi=60,profile=self.profile)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"saved.json"
            self.assertEqual(read_adjustments(path,self.keys,self.profile),default_adjustments(self.keys))
            save_adjustments(path,self.keys,self.profile,edits)
            self.assertTrue(settings_match(path,physical,self.profile))
            for lane,edges in read_adjustments(path,physical,self.profile).items():
                for side,px in edges.items():
                    self.assertAlmostEqual(px,edits[lane][side],places=3)
            moved=copy.deepcopy(self.profile)
            moved["corners"] = (np.array(moved["corners"])+[27,35]).tolist()
            self.assertFalse(settings_match(path,physical,moved))
            self.assertFalse(same_measured_group(self.profile,moved))
            self.assertEqual(read_adjustments(path,physical,moved),default_adjustments(physical))
            changed=copy.deepcopy(self.profile)
            changed["registration"]["dy_px"]+=10
            self.assertFalse(settings_match(path,physical,changed))

    def test_corrected_edges_survive_a_noisy_white_contour_and_real_translation(self):
        key=self.original[1]
        edits=default_adjustments(self.keys)
        edits["2"]={"top":-2.,"bottom":6.}
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"geometry.json"
            save_adjustments(path,self.keys,self.profile,edits)
            original=apply_adjustments(self.keys,edits,self.profile)[1]
            shifted=copy.deepcopy(self.profile)
            shifted["corners"]=(np.asarray(shifted["corners"])+[1.,-12.]).tolist()
            moved=[]
            for k in self.keys:
                p=k.rgb_polygon+np.float32([1.,-12.])
                if k is key:
                    p[[0,1],1] += 2.
                    p[[4,5],1] -= 3.
                moved.append(replace(k,rgb_polygon=p))
            self.assertTrue(settings_match(path,moved,shifted))
            self.assertTrue(same_measured_group(self.profile,shifted))
            restored=apply_adjustments(moved,read_adjustments(path,moved,shifted),shifted)[1]
            np.testing.assert_allclose(restored.rgb_polygon[[0,1,4,5]],original.rgb_polygon[[0,1,4,5]]+[1.,-12.],atol=.01)


if __name__=="__main__":
    unittest.main()
