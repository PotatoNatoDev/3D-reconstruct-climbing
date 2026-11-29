#!/usr/bin/env python3
"""Add camera-space positions to a pose JSON from pose_extract.py.

FIXED CAMERA ONLY. The camera is the origin, looking down +z (OpenCV convention:
x right, y down, z forward). For each frame we find the translation that makes the
hip-centered 3D skeleton project onto the 2D landmarks of a pinhole camera.
Rotation is assumed to be identity (MediaPipe world axes ~ camera axes).

Usage:
    python add_translation.py climb_pose.json
    python add_translation.py climb_pose.json --focal-px 1450
    python add_translation.py climb_pose.json --focal-scale 0.8 -o out.json

Adds to each detected frame:
    "cam":     [[x, y, z] * 33]   joints in camera space, meters
    "hip_cam": [x, y, z]          hip-center position in camera space, meters
and to meta:
    "camera":  {focal_px, width, height, ...}
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

MIN_DEPTH = 0.3  # meters; anything closer than this is a failed fit


def solve_translation(world, image, W, H, f, min_vis):
    """world: (33,4) hip-centered meters; image: (33,4) normalized.

    Pinhole model with R = I:  u = f*(X+tx)/(Z+tz)  =>  f*tx - u*tz = u*Z - f*X
    (same for v / ty). Linear in (tx, ty, tz), solved by weighted least squares.
    Returns (t, median reprojection error in px) or (None, None).
    """
    cx, cy = W / 2.0, H / 2.0
    idx = np.where(world[:, 3] > min_vis)[0]
    if len(idx) < 6:
        return None, None
    X, Y, Z = world[idx, 0], world[idx, 1], world[idx, 2]
    wgt = world[idx, 3]
    u = image[idx, 0] * W - cx
    v = image[idx, 1] * H - cy
    zeros = np.zeros_like(u)
    A = np.vstack([
        np.stack([np.full_like(u, f), zeros, -u], axis=1),
        np.stack([zeros, np.full_like(v, f), -v], axis=1),
    ])
    b = np.concatenate([u * Z - f * X, v * Z - f * Y])
    ww = np.concatenate([wgt, wgt])[:, None]
    t, *_ = np.linalg.lstsq(A * ww, b * ww[:, 0], rcond=None)

    depth = Z + t[2]
    if t[2] < MIN_DEPTH or np.any(depth <= 0.05):
        return None, None
    err = np.hypot(f * (X + t[0]) / depth - u, f * (Y + t[1]) / depth - v)
    return t, float(np.median(err))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pose_json", type=Path)
    ap.add_argument("-o", "--output", type=Path, default=None,
                    help="output path (default: overwrite the input file's *_cam.json sibling)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--focal-px", type=float, help="focal length in pixels (overrides --focal-scale)")
    g.add_argument("--focal-scale", type=float, default=0.75,
                   help="focal length as a multiple of the longer frame side (default 0.75, ~26mm-equiv phone main camera)")
    ap.add_argument("--min-vis", type=float, default=0.5, help="min joint visibility used in the fit (default 0.5)")
    args = ap.parse_args()

    data = json.loads(args.pose_json.read_text())
    meta = data["meta"]
    W, H = meta["width"], meta["height"]
    f = args.focal_px or args.focal_scale * max(W, H)
    out = args.output or args.pose_json.with_name(args.pose_json.stem.removesuffix("_cam") + "_cam.json")

    detected = fitted = 0
    tz_all, err_all = [], []
    for fr in data["frames"]:
        fr.pop("cam", None)
        fr.pop("hip_cam", None)
        if not fr.get("detected"):
            continue
        detected += 1
        world = np.asarray(fr["world"], dtype=float)
        image = np.asarray(fr["image"], dtype=float)
        t, err = solve_translation(world, image, W, H, f, args.min_vis)
        if t is None:
            continue
        fitted += 1
        tz_all.append(t[2])
        err_all.append(err)
        fr["cam"] = np.round(world[:, :3] + t, 4).tolist()
        fr["hip_cam"] = np.round(t, 4).tolist()

    meta["camera"] = {
        "focal_px": round(float(f), 2),
        "width": W,
        "height": H,
        "model": "pinhole, no distortion, principal point at image center; translation-only fit (R = identity)",
    }
    out.write_text(json.dumps(data, separators=(",", ":")))

    if not fitted:
        sys.exit("No frames could be fitted (too few confident joints?).")
    tz = np.array(tz_all)
    print(f"focal = {f:.0f} px ({f / max(W, H):.2f} x longer side)")
    print(f"fitted {fitted}/{detected} detected frames -> {out}")
    print(f"depth (tz): median {np.median(tz):.2f} m, range {tz.min():.2f} to {tz.max():.2f} m")
    print(f"median reprojection error: {np.median(err_all):.1f} px (typically a few px to tens of px)")
    print("Tip: tz scales ~linearly with focal length; measure your real distance once and adjust --focal-px to match.")


if __name__ == "__main__":
    main()