"""Benchmark the live observation stages on a training archive without opening a device."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import chain
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .archive import replay
from .fast_rules import FastRuleDetector
from .fusion import associate
from .hands import HandTracker
from .surfaces import Baseline, KeySurface, SurfaceExtractor


def profile_training_take(path, observation_limit=240):
    manifest=json.loads((Path(path)/"manifest.json").read_text(encoding="utf-8"))
    if manifest.get("split")!="train":
        raise ValueError("Profiler requires a take preassigned to training")
    keys=[KeySurface(k["note"],k["midi"],k["lane"],k["key_type"],k["pitch_source"],
                     np.float32(k["rgb_polygon"]),np.float32(k["depth_polygon"]),
                     {n:np.float32(poly) for n,poly in k["regions"].items()}) for k in manifest["keys"]]
    measurements=defaultdict(list)
    phases=Counter()
    fields=missing=equal_frames=0
    with ExitStack() as stack:
        frames=replay(path)
        stack.callback(frames.close)
        baseline_frames=[]
        for frame in frames:
            if frame.analysis["phase"]!="baseline":
                break
            baseline_frames.append(frame.depth_mm)
        else:
            raise ValueError("No performance found")
        baseline=Baseline.from_frames(baseline_frames)
        live_surface=SurfaceExtractor(keys,baseline)
        saved_mask_surface=SurfaceExtractor(keys,baseline)
        detector=FastRuleDetector(k.note for k in keys)
        tracker=stack.enter_context(HandTracker(registration=manifest["setup_profile"]["registration"]))
        tracker.set_reference(baseline.median_mm)
        for i,f in enumerate(chain([frame],frames)):
            if i<observation_limit:
                start=perf_counter_ns()
                hands,mask=tracker.observe(f.bgr,f.depth_mm,f.timestamp_s)
                hand_end=perf_counter_ns()
                features=live_surface.measure(f.depth_mm,mask)
                region_end=perf_counter_ns()
                associate(keys,hands,features)
                fusion_end=perf_counter_ns()
                detector.update(f.timestamp_s,features)
                end=perf_counter_ns()
                if i>=5:
                    measurements["hand_tracker_and_geometry"].append(hand_end-start)
                    measurements["surface"].append(region_end-hand_end)
                    measurements["association"].append(fusion_end-region_end)
                    measurements["rule"].append(end-fusion_end)
                    measurements["observation_total"].append(end-start)
            # Archived hand masks isolate the surface comparison from any
            # variation of a newly initialized MediaPipe tracking graph.
            values=saved_mask_surface.measure(f.depth_mm,f.analysis["hand_mask"])
            original=f.analysis["features"]
            identical=True
            for note,row in values.items():
                fields+=len(row)
                missing+=sum(v is None for v in row.values())
                identical &= all(k in original[note] and original[note][k]==v for k,v in row.items())
            equal_frames+=identical
            phases[f.analysis["phase"]]+=1
    timing={}
    for stage,ns in measurements.items():
        v=np.asarray(ns)*1e-6
        timing[stage]=dict(median_ms=float(np.median(v)),mean_ms=float(v.mean()),p95_ms=float(np.percentile(v,95)))
    return dict(session_id=manifest["session_id"],split=manifest["split"],frames=sum(phases.values()),
                phase_frames=phases,matching_surface_frames=equal_frames,fields=fields,missing_values=missing,
                timing_frames=len(measurements["observation_total"]),excluded_warmup=5,timing=timing,
                scope="Offline playback; timing excludes archive decoding, display, and the separate parity check.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("session",type=Path)
    p.add_argument("--observation-frames",type=int,default=240)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    report=profile_training_take(args.session,args.observation_frames)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(f"Identical surface fields on {report['matching_surface_frames']}/{report['frames']} frames.")
    if report["matching_surface_frames"]!=report["frames"]:
        raise SystemExit(1)


if __name__=="__main__":
    main()
