import json
from pathlib import Path
import unittest

import cv2
import numpy as np

from mlpiano.surfaces import Baseline, SurfaceExtractor, calibrate_layout, keyboard_check, load_keys


FIXTURE = Path(__file__).with_name("fixtures") / "komplete_dark_empty.npz"


class FixedKeyboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(FIXTURE,allow_pickle=False) as data:
            cls.rgb = data["bgr"]
            cls.depth = data["depth_mm"]
        cls.profile = calibrate_layout(cls.rgb,cls.depth)

    def test_real_static_geometry_without_octave_guess(self):
        geometry = load_keys(self.rgb,profile=self.profile)
        self.assertEqual([k.note for k in geometry],["W1","B1","W2","B2","W3","W4","B4","W5"])
        self.assertTrue(all(k.midi is None for k in geometry))
        self.assertTrue(keyboard_check(self.rgb,profile=self.profile)["pattern_matches"])
        for k in geometry:
            self.assertIn("rear",k.regions)
            self.assertIn("middle",k.regions)
        # Individual narrow dark seam troughs are visible on the white front in this frame.
        rightmost = geometry[0].rgb_polygon[0,0]
        self.assertLess(abs(rightmost-332),2)
        self.assertLess(self.profile["registration"]["heldout_x_max_px"],3.5)
        json.dumps(self.profile,allow_nan=False)

    def test_midi_names_and_mismatch(self):
        geometry=load_keys(self.rgb,anchor_midi=72,profile=self.profile)
        self.assertEqual([k.note for k in geometry],["C5","C#5","D5","D#5","E5","F5","F#5","G5"])
        with self.assertRaisesRegex(ValueError,"anchor"):
            load_keys(self.rgb,anchor_midi=74,profile=self.profile)

    def test_synthetic_remount_and_unobservable_registration(self):
        for angle in (-6,4):
            transform=cv2.getRotationMatrix2D((320,240),angle,1)
            transform[:,2]+=[20,50]
            rgb=cv2.warpAffine(self.rgb,transform,(640,480))
            depth=cv2.warpAffine(self.depth,transform,(640,480),flags=cv2.INTER_NEAREST)
            geometry=load_keys(rgb,profile=calibrate_layout(rgb,depth))
            self.assertEqual(len(geometry),8)
            self.assertTrue(all("rear" in k.regions for k in geometry))
        with self.assertRaisesRegex(ValueError,"registration"):
            calibrate_layout(self.rgb,np.full_like(self.depth,720))

    def test_baseline_noise_holes_and_absolute_surface_slope(self):
        depth = np.tile(np.arange(32,dtype=np.uint16)+640,(16,1))
        frames = np.stack([depth-2,depth-1,depth,depth+1,depth+2])
        frames[:,2,3]=0
        base=Baseline.from_frames(frames)
        self.assertAlmostEqual(base.median_mm[7,7],647)
        self.assertAlmostEqual(base.noise_mm[7,7],1.4826,places=4)
        self.assertTrue(np.isnan(base.median_mm[2,3]))
        self.assertEqual(base.valid_fraction[2,3],0)

    def test_synthetic_five_resting_contacts_partial_chord_and_missing(self):
        keys = [k for k in load_keys(self.rgb,profile=self.profile) if k.key_type=="white"]
        scene=np.tile(np.arange(640,dtype=np.uint16)//4 + 600,(480,1))
        base=Baseline.from_frames([scene]*3)
        measure=SurfaceExtractor(keys,base)
        mask=np.zeros_like(scene,np.uint8)
        for key in keys:
            for patch in ("front_left","front_right","inner_left","inner_right"):
                cv2.fillPoly(mask,[np.rint(key.regions[patch]).astype(np.int32)],1)
        rest=scene.copy()
        rest[mask.astype(bool)]-=24
        # Five resting fingertips cover the four front regions of every key.
        # Physically distinct synthetic depressions survive in two rear patches.
        feed=rest.copy()
        for k in (keys[1],keys[3]):
            surface=np.zeros_like(mask)
            cv2.fillPoly(surface,[np.rint(k.depth_polygon).astype(np.int32)],1)
            feed[(surface!=0)&(mask==0)]+=8
        quiet=measure.measure(rest,mask)
        self.assertTrue(all(v["delta_mm"]==0 and v["reliable"] for v in quiet.values()))
        pressed=measure.measure(feed,mask)
        self.assertEqual([pressed[k.note]["delta_mm"] for k in keys],[0,8,0,8,0])
        hidden=measure.measure(feed,np.ones_like(mask))
        self.assertTrue(all(not v["reliable"] and v["delta_mm"] is None for v in hidden.values()))
        missing=measure.measure(np.zeros_like(scene))
        self.assertTrue(all(v["valid_fraction"]==0 and v["delta_mm"] is None for v in missing.values()))
        json.dumps(missing,allow_nan=False)


if __name__=="__main__":
    unittest.main()
