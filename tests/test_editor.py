import copy
from pathlib import Path
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from mlpiano.editor import WhiteEditor, VIEW
from mlpiano.surfaces import calibrate_layout, load_keys
from mlpiano.white_layout import default_adjustments


class WhiteEditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(Path(__file__).with_name("fixtures") / "komplete_dark_empty.npz") as data:
            cls.frame = SimpleNamespace(bgr=data["bgr"])
            cls.profile = calibrate_layout(cls.frame.bgr,data["depth_mm"])
        cls.keys = load_keys(cls.frame.bgr,profile=cls.profile)

    def setUp(self):
        self.initial = default_adjustments(self.keys)
        self.pristine = copy.deepcopy(self.initial)
        self.ed = WhiteEditor(self.keys,self.initial,self.profile)
        self.panel = self.ed.draw(self.frame)

    def click(self, action):
        x,y,w,h = self.ed.buttons[action]
        self.ed.handle_mouse(cv2.EVENT_LBUTTONDOWN,x+w//2,y+h//2,0)

    def drag(self, side, dy_native):
        x,y = self.ed.handles[side]
        dest_y = y+int(round(dy_native*VIEW[3]/self.ed.crop[3]))
        self.ed.handle_mouse(cv2.EVENT_LBUTTONDOWN,x,y,0)
        self.ed.handle_mouse(cv2.EVENT_MOUSEMOVE,x+7,dest_y,cv2.EVENT_FLAG_LBUTTON)
        self.ed.handle_mouse(cv2.EVENT_LBUTTONUP,x+7,dest_y,0)

    def test_drag_only_selected_y_axis_and_cancel(self):
        self.assertEqual(self.panel.shape,(704,1120,3))
        selected = self.ed.selected
        before = copy.deepcopy(self.ed.adjustments)
        poly_before = self.ed.keys[0].rgb_polygon.copy()
        self.drag("top",3)
        self.assertAlmostEqual(self.ed.adjustments[selected]["top"],before[selected]["top"]-3,delta=.1)
        self.assertEqual(self.ed.adjustments[selected]["bottom"],before[selected]["bottom"])
        for lane, entry in self.ed.adjustments.items():
            if lane != selected:
                self.assertEqual(entry,before[lane])
        np.testing.assert_allclose(self.ed.keys[0].rgb_polygon[:,0],poly_before[:,0])
        self.click("cancel")
        self.assertEqual(self.ed.outcome,"cancel")
        self.assertEqual(self.initial,self.pristine)

    def test_group_nudges_reset_and_save(self):
        initial=copy.deepcopy(self.ed.adjustments)
        self.click("all")
        self.click(("bottom",-1))
        for lane, entry in self.ed.adjustments.items():
            self.assertAlmostEqual(entry["bottom"],initial[lane]["bottom"]-1,delta=.1)
            self.assertEqual(entry["top"],initial[lane]["top"])
        self.click("reset")
        self.assertEqual(self.ed.adjustments,initial)
        self.click("save")
        self.assertEqual(self.ed.outcome,"save")

    def test_rgb_selection_snap_to_limit_and_no_contour_crossing(self):
        key=self.ed.keys[-1]
        pt=(key.rgb_polygon[0]+key.rgb_polygon[2])*.5
        sx,sy=np.rint(self.ed._to_panel(pt)).astype(int)
        self.ed.handle_mouse(cv2.EVENT_LBUTTONDOWN,int(sx),int(sy),0)
        self.assertEqual(self.ed.selected,str(key.lane))
        self.drag("top",10000)
        self.assertIn("limit reached",self.ed.message)
        top_y=self.ed.handles["top"][1]
        self.assertLess(top_y,self.ed.handles["bottom"][1])


if __name__ == "__main__":
    unittest.main()
