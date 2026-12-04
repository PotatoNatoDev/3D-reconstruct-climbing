#!/usr/bin/env python3
"""Run the RTMW whole-body 2D pose detector (rtmlib) over every frame of a video.

    python -m climb3d.detect climb.mp4                       # -> climb_kp2d.npz
    python -m climb3d.detect climb.mp4 --max-frames 300      # quick test
    python -m climb3d.detect climb.mp4 --mode lightweight    # faster, less accurate

No smoothing happens here: this is the raw measurement the Kalman smoother consumes.
If several people are detected (belayer, spotter), the climber is kept: the most
confident person on the first frame, then whoever is closest to the previous pick.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import io
from .skeletons import WHOLEBODY


class Detector:
    """RTMW whole-body model via rtmlib: 133 points incl. hands and feet."""
    skeleton = WHOLEBODY

    def __init__(self, mode: str):
        from rtmlib import Wholebody
        self.name = f"rtmlib-wholebody-{mode}"
        self.model = Wholebody(mode=mode, backend="onnxruntime", device="cpu")

    def __call__(self, bgr):
        kpts, scores = self.model(bgr)
        kpts = np.asarray(kpts, np.float32).reshape(-1, 133, 2)
        scores = np.asarray(scores, np.float32).reshape(-1, 133)
        return kpts, scores


def pick_person(kpts, scores, prev_center, min_score=0.3):
    """Index of the climber among the detections, or None."""
    if len(kpts) == 0:
        return None
    mean_conf = scores.mean(axis=1)
    if prev_center is None or len(kpts) == 1:
        return int(np.argmax(mean_conf))
    cand = np.flatnonzero(mean_conf >= min_score)
    if len(cand) == 0:
        return int(np.argmax(mean_conf))
    centers = np.array([_center(kpts[i], scores[i]) for i in cand])
    return int(cand[np.argmin(np.linalg.norm(centers - prev_center, axis=1))])


def _center(k, s, thr=0.3):
    good = s >= thr
    return k[good].mean(axis=0) if good.any() else k.mean(axis=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("-o", "--output", type=Path)
    ap.add_argument("--mode", choices=["lightweight", "balanced", "performance"], default="balanced",
                    help="model size (default balanced; performance is slow on CPU)")
    ap.add_argument("--stride", type=int, default=1, help="use every Nth frame")
    ap.add_argument("--max-frames", type=int, help="stop after this many processed frames")
    args = ap.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        sys.exit(f"Could not open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = args.output or args.video.with_name(args.video.stem + "_kp2d.npz")

    det = Detector(args.mode)
    K = len(det.skeleton.joints)
    all_k, all_s, frames = [], [], []
    prev_center = None
    width = height = 0
    idx, t0 = 0, time.time()
    while True:
        ok, bgr = cap.read()
        if not ok or (args.max_frames and len(frames) >= args.max_frames):
            break
        if idx % args.stride == 0:
            height, width = bgr.shape[:2]
            kp, sc = det(bgr)
            i = pick_person(kp, sc, prev_center)
            if i is None:
                all_k.append(np.full((K, 2), np.nan, np.float32))
                all_s.append(np.zeros(K, np.float32))
            else:
                all_k.append(kp[i])
                all_s.append(sc[i])
                prev_center = _center(kp[i], sc[i])
            frames.append(idx)
            if len(frames) % 50 == 0:
                rate = len(frames) / (time.time() - t0)
                left = (min(total, args.max_frames * args.stride if args.max_frames else total) - idx) / args.stride
                print(f"  frame {idx}/{total}  {rate:.1f} fps  ~{left / rate:.0f}s left", file=sys.stderr)
        idx += 1
    cap.release()

    kpts, scores = np.stack(all_k), np.stack(all_s)
    found = scores.max(axis=1) > 0
    io.save(out, kpts=kpts, scores=scores, frames=np.array(frames, np.int32),
            video=str(args.video), fps=fps, width=width, height=height,
            skeleton=det.skeleton.name, detector=det.name, stride=args.stride)
    p = np.percentile(scores[found], [5, 50, 95]) if found.any() else [0, 0, 0]
    print(f"Done: person found in {found.sum()}/{len(frames)} frames -> {out}")
    print(f"Score percentiles (5/50/95): {p[0]:.2f} / {p[1]:.2f} / {p[2]:.2f}")


if __name__ == "__main__":
    main()
