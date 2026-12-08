"""Exercise real entry points with replayed empty pixels and a test-only camera clock."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from mlpiano.acquisition import Frame
from mlpiano.archive import replay
from mlpiano.reprocess import reprocess
from mlpiano.surfaces import calibrate_layout, load_keys
from mlpiano.trial import ROOT, run
from mlpiano.white_layout import default_adjustments,save_adjustments


class SavedCaptureTests(unittest.TestCase):
    def test_next_capture_and_replay_use_the_saved_white_geometry(self):
        with np.load(Path(__file__).parent/"fixtures/komplete_dark_empty.npz") as data:
            bgr,raw=data["bgr"],data["depth_mm"]
        profile=calibrate_layout(bgr,raw)
        keys=load_keys(bgr,profile=profile)

        class StaticInput:
            description={"source":"test fixture repeated", "requested_fps":30}

            def __enter__(self):
                self.index=0
                return self

            def read(self):
                self.index+=1
                return Frame(bgr,raw,self.index/30.,{"depth_frame_index":self.index})

            def __exit__(self,*exc):
                pass

        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"edges.json"
            adjustments=default_adjustments(keys)
            adjustments["3"]={"top":5.,"bottom":6.}
            save_adjustments(path,keys,profile,adjustments)
            args=SimpleNamespace(armed=True,static_seconds=.1,plan=ROOT/"configs/dark_pilot.json",
                                 output=Path(d)/"sessions",environment="synthetic timing on archived empty image")
            with (patch("mlpiano.trial.WHITE_SETTINGS",path),patch("mlpiano.trial.Camera",StaticInput),
                  patch("mlpiano.trial.LIVE",Path(d)/"status"),patch("mlpiano.trial.show",return_value=0),
                  patch("mlpiano.trial.cv2.namedWindow"),patch("mlpiano.trial.cv2.resizeWindow"),
                  patch("mlpiano.trial.cv2.destroyAllWindows")):
                folder=run(args)
            manifest=json.loads((folder/"manifest.json").read_text())
            self.assertEqual([k["note"] for k in manifest["keys"]],["W1","W2","W3","W4","W5"])
            self.assertAlmostEqual(manifest["white_adjustments"]["3"]["top"],5.,places=3)
            old=next(k for k in keys if k.note=="W3").rgb_polygon
            new=np.float32(manifest["keys"][2]["rgb_polygon"])
            np.testing.assert_allclose(old[:,0],new[:,0])
            self.assertAlmostEqual(old[0,1]-new[0,1],5.,places=3)
            original=[f for f in replay(folder) if f.analysis["phase"]!="baseline"]
            rebuilt=[f for f in reprocess(folder) if f.analysis["phase"]!="baseline"]
            self.assertGreater(len(original),0)
            self.assertEqual([f.analysis["features"] for f in original],[f.analysis["features"] for f in rebuilt])
