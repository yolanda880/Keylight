"""Compare cropped ROI statistics with a full-image reference, including border occlusion."""
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from mlpiano.surfaces import Baseline, SurfaceExtractor


def box(x0,y0,x1,y1):
    return np.float32([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])


class SurfaceParityTests(unittest.TestCase):
    def test_interpolation_noise_and_radius_one_halo(self):
        rng=np.random.default_rng(985)
        shape=(50,70)
        scene=rng.integers(600,610,size=shape,dtype=np.uint16)
        jitter=rng.integers(-2,3,size=(12,*shape),dtype=np.int16)
        baseline=Baseline.from_frames((scene+jitter).astype(np.uint16))
        regions={"front":box(12,4,17,10),"middle":box(20,9,22,16),"rear":box(30,14,34,20)}
        key=SimpleNamespace(note="C4",regions=regions)
        extractor=SurfaceExtractor([key],baseline)
        rows={name:np.zeros(shape,np.uint8) for name in regions}
        for name,mask in rows.items():
            cv2.fillPoly(mask,[regions[name].astype(np.int32)],1)
        for frame in range(11):
            depth=(scene+rng.integers(-2,3,size=shape,dtype=np.int16)).astype(np.uint16)
            depth[4:6,11]=580  # Significant depth foreground immediately outside the crop's measured key.
            depth[7:9,15]=0
            depth[15:20,32]=650  # Background farther than the allowed travel.
            hand=np.zeros(shape,bool)
            hand[3,12:16]=True  # Outside the sampling polygon, inside its mixed-depth margin.
            if frame==6:
                hand[:]=True
            output=extractor.measure(depth,hand)["C4"]

            delta=depth.astype(np.float32)-baseline.median_mm
            valid=(depth>0) & (baseline.valid_fraction>=.7) & (baseline.noise_mm<=5.)
            hidden=hand | (valid & (delta < -np.maximum(4.,3*baseline.noise_mm)))
            hidden=cv2.dilate(hidden.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
            candidates=valid & ~hidden & (delta<=35.)
            centers,noises=[],[]
            for name,roi in rows.items():
                selected=roi.astype(bool) & candidates
                self.assertEqual(output[name+"_visible_fraction"],selected.sum()/roi.sum())
                self.assertEqual(output[name+"_occluded_fraction"],hidden[roi.astype(bool)].mean())
                sufficient=selected.sum()>=max(6,.22*roi.sum())
                quartiles=np.percentile(delta[selected],[25,50,75]) if sufficient else [None]*3
                q1,center,q3=quartiles
                if sufficient:
                    noise=float(np.median(baseline.noise_mm[selected]))
                    if q3-q1<=max(4.,3*noise):
                        centers.append(center)
                        noises.append(noise)
                    else:
                        center=None
                self.assertEqual(output[name+"_q25_mm"],q1)
                self.assertEqual(output[name+"_delta_mm"],center)
                self.assertEqual(output[name+"_q75_mm"],q3)
            self.assertEqual(output["delta_mm"],float(np.median(centers)) if centers else None)
            self.assertEqual(output["noise_mm"],float(np.median(noises)) if centers else None)

    def test_regions_outside_image_stay_unobserved(self):
        sample=np.full((10,11),500,np.uint16)
        base=Baseline.from_frames([sample]*3)
        key=SimpleNamespace(note="W1",regions={"off_image":box(25,18,29,24)})
        info=SurfaceExtractor([key],base).measure(sample)["W1"]
        self.assertEqual(info["usable_regions"],0)
        self.assertIsNone(info["off_image_delta_mm"])
