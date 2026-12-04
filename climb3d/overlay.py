#!/usr/bin/env python3
"""Draw a 2D keypoint track on top of its video.

    python -m climb3d.overlay climb_kp2d_smooth.npz           # -> climb_kp2d_smooth_overlay.mp4
    python -m climb3d.overlay climb_kp2d_smooth.npz --side-by-side
    python -m climb3d.overlay climb_kp2d.npz                  # raw detections only

Legend (smoothed files):
    coloured skeleton   smoothed pose (left side warm, right side cool); fades
                        as the smoother gets less certain
    small grey dots     detections the filter accepted
    red crosses         detections rejected as outliers
    "L/R swap" label    the detector mixed up left and right limbs; fixed
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from . import io

LEFT, RIGHT, MID = (40, 140, 255), (255, 160, 40), (220, 220, 220)  # BGR


def side_color(skel, a, b):
    na, nb = skel.joints[a], skel.joints[b]
    if na.startswith("left") and nb.startswith("left"):
        return LEFT
    if na.startswith("right") and nb.startswith("right"):
        return RIGHT
    return MID


def draw(frame, kp, skel, std=None, scale=1.0, thick=3):
    ok = np.isfinite(kp).all(axis=1)
    # certainty in [0.25, 1]: full colour when std is ~ a few px
    cert = np.ones(len(kp)) if std is None else np.clip(1.0 - std / (40.0 * scale), 0.25, 1.0)
    for a, b in skel.edges:
        if ok[a] and ok[b]:
            c = np.array(side_color(skel, a, b)) * min(cert[a], cert[b])
            t = thick if (a < 23 and b < 23) else max(1, thick - 2)   # thinner fingers
            cv2.line(frame, tuple(np.round(kp[a]).astype(int)), tuple(np.round(kp[b]).astype(int)),
                     c.tolist(), t, cv2.LINE_AA)
    for j in skel.draw:
        if ok[j]:
            cv2.circle(frame, tuple(np.round(kp[j]).astype(int)), thick, (255, 255, 255), -1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--output", type=Path)
    ap.add_argument("--video", type=Path, help="override the video path stored in the file")
    ap.add_argument("--side-by-side", action="store_true", help="raw detections left, smoothed right")
    ap.add_argument("--min-conf", type=float, default=0.3, help="hide raw detections below this")
    ap.add_argument("--max-width", type=int, default=1080, help="downscale output to this width per panel")
    args = ap.parse_args()

    d = io.load(args.input)
    skel = io.skeleton_of(d)
    smoothed = "raw_kpts" in d
    video = args.video or Path(d["video"])
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Could not open video: {video} (use --video)")

    W, H = d["width"], d["height"]
    s = min(1.0, args.max_width / W)
    w, h = int(W * s) // 2 * 2, int(H * s) // 2 * 2
    panels = 2 if (args.side_by_side and smoothed) else 1
    out = args.output or args.input.with_name(args.input.stem + "_overlay.mp4")
    fps = d["fps"] / d["stride"]
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w * panels, h))

    raw_k = d["raw_kpts"] if smoothed else d["kpts"]
    raw_s = d["raw_scores"] if smoothed else d["scores"]
    rows = {f: i for i, f in enumerate(d["frames"])}
    thick = max(2, round(4 * s * H / 1920))
    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok or idx > d["frames"][-1]:
            break
        if idx in rows:
            r = rows[idx]
            img = cv2.resize(bgr, (w, h)) if s != 1.0 else bgr.copy()
            rk = raw_k[r] * s
            shown = raw_s[r] >= args.min_conf
            if panels == 2:
                left = img.copy()
                rk_masked = np.where(shown[:, None], rk, np.nan)
                draw(left, rk_masked, skel, scale=s, thick=thick)
                cv2.putText(left, "raw", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
            if smoothed:
                mk = d["meas_kpts"][r] * s
                mshown = d["meas_scores"][r] >= args.min_conf
                for j in skel.draw:
                    if mshown[j] and np.isfinite(mk[j]).all():
                        p = tuple(np.round(mk[j]).astype(int))
                        if d["used"][r, j]:
                            cv2.circle(img, p, 2, (160, 160, 160), -1, cv2.LINE_AA)
                        else:
                            cv2.drawMarker(img, p, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 12, 2)
                draw(img, d["kpts"][r] * s, skel, std=d["std"][r] * s, scale=s, thick=thick)
                label = "smoothed"
            else:
                draw(img, np.where(shown[:, None], rk, np.nan), skel, scale=s, thick=thick)
                label = "raw"
            if smoothed and d["swapped"][r].any():
                label += "  L/R swap"
            cv2.putText(img, f"{label}  f{idx}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
            writer.write(np.hstack([left, img]) if panels == 2 else img)
        idx += 1
    cap.release()
    writer.release()
    print(f"-> {out}")


if __name__ == "__main__":
    main()
