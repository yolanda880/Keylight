"""Recompute features from the full archived images without opening a camera or MIDI port."""
import argparse
import json
from pathlib import Path
import numpy as np

from .archive import replay
from .hands import HandTracker
from .surfaces import Baseline, KeySurface, SurfaceExtractor, calibrate_layout, load_keys
from .fusion import associate


def reprocess(directory, *, recalibrate=False):
    manifest=json.loads((Path(directory)/"manifest.json").read_text(encoding="utf-8"))
    baseline_frames=[]
    tracker=None
    try:
        for frame in replay(directory):
            phase=frame.analysis["phase"]
            if phase=="baseline":
                if tracker is not None:
                    raise ValueError("Unexpected second baseline during performance")
                baseline_frames.append(frame.depth_mm)
                empty_bgr=frame.bgr
                yield frame
                continue
            if tracker is None:
                if len(baseline_frames)<3:
                    raise ValueError("Missing hands-free reference frames")
                baseline=Baseline.from_frames(baseline_frames)
                profile=(calibrate_layout(empty_bgr,baseline_frames[-1]) if recalibrate else manifest["setup_profile"])
                if recalibrate:
                    keys=load_keys(empty_bgr,anchor_midi=manifest.get("anchor_midi"),profile=profile)
                    if "white_adjustments" in manifest:
                        from .white_layout import apply_adjustments
                        keys=apply_adjustments(keys,manifest["white_adjustments"],profile)
                else:
                    keys=[KeySurface(key["note"],key["midi"],key["lane"],key["key_type"],key["pitch_source"],
                                    np.float32(key["rgb_polygon"]),np.float32(key["depth_polygon"]),
                                    {name:np.float32(poly) for name,poly in key["regions"].items()})
                          for key in manifest["keys"]]
                extractor=SurfaceExtractor(keys,baseline)
                tracker=HandTracker(registration=profile["registration"])
                tracker.set_reference(baseline.median_mm)
                baseline_frames.clear()
            hands,mask=tracker.observe(frame.bgr,frame.depth_mm,frame.timestamp_s)
            features=extractor.measure(frame.depth_mm,mask)
            associate(keys,hands,features)
            frame.analysis.update(hands=hands,hand_mask=mask,features=features)
            yield frame
    finally:
        if tracker is not None:
            tracker.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("session",type=Path)
    p.add_argument("--output",type=Path,required=True,help="New JSONL file for per-frame observations")
    p.add_argument("--recalibrate",action="store_true",help="Re-detect this session's layout from its empty reference")
    args=p.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as output:
        for frame in reprocess(args.session,recalibrate=args.recalibrate):
            row={k:v for k,v in frame.analysis.items() if k!="hand_mask"}
            row.update(timestamp_s=frame.timestamp_s,mask_pixels=int(frame.analysis["hand_mask"].sum()))
            output.write(json.dumps(row,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
