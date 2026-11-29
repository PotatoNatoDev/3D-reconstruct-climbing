#!/usr/bin/env python3
"""Clean up noisy per-frame pose tracks (fixed camera).

Reads a *_cam.json produced by add_translation.py and writes a smoothed copy.
Everything runs offline over the whole clip, so nothing lags behind the video.

Pipeline:
  1. mask          joints below --min-vis (and undetected frames) count as missing
  2. outliers      Hampel filter (rolling median + MAD) removes isolated jumps,
                   e.g. a limb flipping for a few frames
  3. gaps          short holes (<= --max-gap-sec) are linearly interpolated;
                   longer holes stay empty
  4. smooth        One Euro filter run forward AND backward, then averaged (zero lag).
                   Heavy smoothing when a joint is slow, light when it is fast.
                   Applied to the 3D joints and the 2D landmarks separately.
  5. bones         every bone is rescaled to its median length over the clip
                   (kinematic tree rooted at the hips)
  6. translation   re-solved from the cleaned joints. Depth (tz) is smoothed much
                   harder than x/y, then x/y are re-solved with that depth held
                   fixed so the overlay stays aligned with the 2D landmarks.

Filtering happens in units of "torso lengths", so the settings don't depend on how
far the climber is from the camera.

Usage:
    python smooth.py climb_pose_cam.json
    python smooth.py climb_pose_cam.json -o clean.json --min-cutoff 0.7 --beta 1.5

The output also keeps the raw data (raw_world, raw_image, raw_cam, raw_hip_cam) so
viewer.html can compare the two. Joint confidence in the output:
    0.45 = interpolated      0.20 = held from the nearest good frame
Running smooth.py on its own output re-processes the raw data (it does not stack).
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, str(Path(__file__).resolve().parent))
from add_translation import solve_translation  # noqa: E402

NUM_LM = 33
FIRST_BODY = 11          # landmarks 0-10 are face points
VIS_INTERP = 0.45
VIS_HELD = 0.20
VIS_USABLE = 0.30        # joints above this (i.e. not merely held) may position the body in x/y
MIN_JOINTS = 8           # a frame needs at least this many body joints to be kept
MIN_DEPTH_STEP = 0.05    # meters; hampel floor for the depth track

# (child, parent) in processing order. Hips / shoulders are handled separately.
TREE = [
    (13, 11), (15, 13), (17, 15), (19, 15), (21, 15),
    (14, 12), (16, 14), (18, 16), (20, 16), (22, 16),
    (25, 23), (27, 25), (29, 27), (31, 27),
    (26, 24), (28, 26), (30, 28), (32, 28),
]
LIMB_BONES = [(11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28)]


# ----------------------------------------------------------------------------- filters

def hampel(x, window, n_sigmas, floor):
    """Outlier mask for x (N, S) with NaN = missing. A sample is an outlier if it is more
    than max(n_sigmas * 1.4826 * MAD, floor) away from the rolling median."""
    h = window // 2
    pad = np.full((h, x.shape[1]), np.nan)
    win = sliding_window_view(np.vstack([pad, x, pad]), window, axis=0)  # (N, S, window)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(win, axis=2)
        mad = np.nanmedian(np.abs(win - med[:, :, None]), axis=2)
    count = (~np.isnan(win)).sum(axis=2)
    thr = np.maximum(n_sigmas * 1.4826 * np.nan_to_num(mad), floor)
    with np.errstate(invalid="ignore"):
        return (np.abs(x - med) > thr) & (count >= 3)


def fill_gaps(x, max_gap):
    """Linearly interpolate NaN runs of at most max_gap samples that have data on both sides."""
    x = x.copy()
    n, s = x.shape
    filled = np.zeros((n, s), dtype=bool)
    for k in range(s):
        nan = np.isnan(x[:, k])
        if not nan.any():
            continue
        d = np.diff(np.concatenate([[0], nan.astype(np.int8), [0]]))
        for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):   # run is [a, b)
            if a == 0 or b == n or (b - a) > max_gap:
                continue
            w = (np.arange(a, b) - (a - 1)) / (b - (a - 1))
            x[a:b, k] = x[a - 1, k] + (x[b, k] - x[a - 1, k]) * w
            filled[a:b, k] = True
    return x, filled


def _alpha(cutoff, dt):
    tau = 1.0 / (2.0 * np.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


def one_euro(x, dt, min_cutoff, beta, d_cutoff):
    """Causal One Euro filter along axis 0, vectorized over columns. NaN = missing; the
    filter restarts after every gap. cutoff = min_cutoff + beta * |smoothed speed|."""
    n, s = x.shape
    out = np.full((n, s), np.nan)
    x_hat = np.full(s, np.nan)
    prev = np.zeros(s)
    dx_hat = np.zeros(s)
    a_d = _alpha(d_cutoff, dt)
    for i in range(n):
        xi = x[i]
        valid = ~np.isnan(xi)
        cont = valid & ~np.isnan(x_hat)
        xs = np.where(valid, xi, 0.0)
        dx = np.where(cont, (xs - prev) / dt, 0.0)
        dxh = np.where(cont, a_d * dx + (1 - a_d) * dx_hat, 0.0)
        a = _alpha(min_cutoff + beta * np.abs(dxh), dt)
        xh = np.where(cont, a * xs + (1 - a) * np.where(cont, x_hat, 0.0), xs)
        x_hat = np.where(valid, xh, np.nan)
        dx_hat, prev = dxh, xs
        out[i] = x_hat
    return out


def smooth_fb(x, dt, min_cutoff, beta, d_cutoff):
    """One Euro forward + backward, averaged: the lag of the two passes cancels."""
    fwd = one_euro(x, dt, min_cutoff, beta, d_cutoff)
    bwd = one_euro(x[::-1], dt, min_cutoff, beta, d_cutoff)[::-1]
    return 0.5 * (fwd + bwd)


def hold_fill(x, valid):
    """Fill invalid rows of x (N, K) from the nearest valid row, preferring the previous one."""
    n = len(x)
    ar = np.arange(n)
    prev = np.maximum.accumulate(np.where(valid, ar, -1))
    nxt = np.minimum.accumulate(np.where(valid, ar, n)[::-1])[::-1]
    pick = np.where(prev >= 0, prev, np.where(nxt < n, nxt, -1))
    out = x.copy()
    ok = pick >= 0
    out[ok] = x[pick[ok]]
    return out


# ----------------------------------------------------------------------------- bones

def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def enforce_bones(w, lens):
    """Return w (N,33,3) with every bone set to its median length. Directions are kept; the
    hips are the root so the body is rebuilt outwards from them."""
    out = w.copy()
    with np.errstate(invalid="ignore", divide="ignore"):
        hc = (w[:, 23] + w[:, 24]) / 2
        if np.isfinite(lens["hip_w"]):
            hd = unit(w[:, 24] - w[:, 23])
            out[:, 23] = hc - hd * lens["hip_w"] / 2
            out[:, 24] = hc + hd * lens["hip_w"] / 2
        sc = (w[:, 11] + w[:, 12]) / 2
        if np.isfinite(lens["torso"]):
            sc = hc + unit(sc - hc) * lens["torso"]
        if np.isfinite(lens["sh_w"]):
            sd = unit(w[:, 12] - w[:, 11])
            out[:, 11] = sc - sd * lens["sh_w"] / 2
            out[:, 12] = sc + sd * lens["sh_w"] / 2
        for c, p in TREE:
            if np.isfinite(lens[(c, p)]):
                out[:, c] = out[:, p] + unit(w[:, c] - w[:, p]) * lens[(c, p)]
    return out


def median_lengths(wu):
    """Median bone lengths from wu (N,33,3, NaN where unusable)."""
    def med(a):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return float(np.nanmedian(a))
    hc = (wu[:, 23] + wu[:, 24]) / 2
    sc = (wu[:, 11] + wu[:, 12]) / 2
    lens = {
        "hip_w": med(np.linalg.norm(wu[:, 23] - wu[:, 24], axis=-1)),
        "sh_w": med(np.linalg.norm(wu[:, 11] - wu[:, 12], axis=-1)),
        "torso": med(np.linalg.norm(sc - hc, axis=-1)),
    }
    for c, p in TREE:
        lens[(c, p)] = med(np.linalg.norm(wu[:, c] - wu[:, p], axis=-1))
    return lens


# ----------------------------------------------------------------------------- stats

def jitter(cam, mask, scale):
    """RMS second difference of body joints in camera space, in torso lengths per frame^2."""
    c = np.where(mask[:, :, None], cam, np.nan)[:, FIRST_BODY:]
    d2 = c[2:] - 2 * c[1:-1] + c[:-2]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.sqrt(np.nanmean(np.sum(d2 ** 2, axis=-1)))) / scale


def bone_cv(w, mask):
    cvs = []
    for a, b in LIMB_BONES:
        m = mask[:, a] & mask[:, b]
        if m.sum() < 5:
            continue
        d = np.linalg.norm(w[m, a] - w[m, b], axis=-1)
        cvs.append(d.std() / d.mean())
    return float(np.mean(cvs)) if cvs else float("nan")


# ----------------------------------------------------------------------------- main

def raw_of(fr, previous_pass):
    """The raw (pre-smoothing) arrays of a frame, or Nones if it had no detection."""
    if previous_pass:
        return fr.get("raw_world"), fr.get("raw_image"), fr.get("raw_cam"), fr.get("raw_hip_cam")
    if fr.get("detected"):
        return fr["world"], fr["image"], fr.get("cam"), fr.get("hip_cam")
    return None, None, None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cam_json", type=Path, help="output of add_translation.py")
    ap.add_argument("-o", "--output", type=Path, default=None, help="default: <name>_smooth.json")
    ap.add_argument("--min-vis", type=float, default=0.5, help="joints below this visibility are treated as missing")
    ap.add_argument("--outlier-window-sec", type=float, default=0.4, help="Hampel window")
    ap.add_argument("--outlier-sigmas", type=float, default=5.0, help="Hampel threshold in MADs (lower = stricter)")
    ap.add_argument("--outlier-floor", type=float, default=0.05,
                    help="smallest deviation (torso lengths) ever called an outlier")
    ap.add_argument("--max-gap-sec", type=float, default=0.3, help="longest gap that gets interpolated")
    ap.add_argument("--min-cutoff", type=float, default=1.0,
                    help="One Euro base cutoff in Hz: lower = smoother when slow (default 1.0)")
    ap.add_argument("--beta", type=float, default=2.0,
                    help="One Euro speed coefficient: higher = less smoothing/lag during fast moves (default 2.0)")
    ap.add_argument("--d-cutoff", type=float, default=1.0, help="One Euro cutoff for the speed estimate, Hz")
    ap.add_argument("--depth-cutoff", type=float, default=0.4, help="low-pass cutoff for depth tz, Hz")
    ap.add_argument("--no-bones", action="store_true", help="skip bone-length enforcement")
    args = ap.parse_args()

    data = json.loads(args.cam_json.read_text())
    meta, frames = data["meta"], data["frames"]
    if "camera" not in meta:
        sys.exit("This file has no camera info. Run add_translation.py first and pass its *_cam.json.")
    W, H, f = meta["width"], meta["height"], meta["camera"]["focal_px"]
    N = len(frames)
    if N < 10:
        sys.exit("Too few frames to smooth.")
    dt = float(np.median(np.diff([fr["t"] for fr in frames])))
    odd = lambda k: max(5, int(round(k)) | 1)
    hwin = odd(args.outlier_window_sec / dt)
    max_gap = int(round(args.max_gap_sec / dt))
    previous_pass = "smoothing" in meta

    # ---- load raw arrays
    world = np.full((N, NUM_LM, 4), np.nan)
    image = np.full((N, NUM_LM, 4), np.nan)
    rawcam = np.full((N, NUM_LM, 3), np.nan)
    raw_fields = []
    for n, fr in enumerate(frames):
        rw, ri, rc, rh = raw_of(fr, previous_pass)
        raw_fields.append((rw, ri, rc, rh))
        if rw is not None:
            world[n] = rw
            image[n] = ri
            if rc is not None:
                rawcam[n] = rc
    vis = world[:, :, 3]
    with np.errstate(invalid="ignore"):
        valid = vis > args.min_vis                                   # (N, 33)
    n_raw_detected = int(np.isfinite(vis[:, 0]).sum())

    # ---- scale: filter in torso lengths
    wm = np.where(valid[:, :, None], world[:, :, :3], np.nan)
    pm = np.where(valid[:, :, None], image[:, :, :2] * [W, H], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        def torso(a):
            return float(np.nanmedian(np.linalg.norm((a[:, 11] + a[:, 12]) / 2 - (a[:, 23] + a[:, 24]) / 2, axis=-1)))
        torso_w, torso_px = torso(wm), torso(pm)
    if not (np.isfinite(torso_w) and np.isfinite(torso_px)):
        sys.exit("No frame has hips and shoulders both visible; nothing to scale by.")

    C = np.concatenate([wm / torso_w, pm / torso_px], axis=2)         # (N, 33, 5)

    # ---- 2. outliers
    flat = C.reshape(N, NUM_LM * 5)
    flagged = hampel(flat, hwin, args.outlier_sigmas, args.outlier_floor).reshape(N, NUM_LM, 5).any(axis=2)
    C[flagged] = np.nan

    # ---- 3. short gaps
    flat, filled = fill_gaps(C.reshape(N, NUM_LM * 5), max_gap)
    interp = filled.reshape(N, NUM_LM, 5)[:, :, 0]

    # ---- 4. smooth
    flat = smooth_fb(flat, dt, args.min_cutoff, args.beta, args.d_cutoff)
    C = flat.reshape(N, NUM_LM, 5)

    nan_j = np.isnan(C[:, :, 0])
    frame_ok = (~nan_j[:, FIRST_BODY:]).sum(axis=1) >= MIN_JOINTS
    held = nan_j & frame_ok[:, None]

    # ---- 5. bone lengths (measured before anything is held/filled)
    usable = ~nan_j & ~interp
    lens = median_lengths(np.where(usable[:, :, None], C[:, :, :3] * torso_w, np.nan))

    # joints with no data nearby: hold the nearest good value; never-seen joints get the raw median
    for j in range(NUM_LM):
        ok = ~nan_j[:, j]
        if ok.any():
            C[:, j] = hold_fill(C[:, j], ok)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                fallback = np.concatenate([np.nanmedian(world[:, j, :3], axis=0) / torso_w,
                                           np.nanmedian(image[:, j, :2] * [W, H], axis=0) / torso_px])
            C[:, j] = np.nan_to_num(fallback)

    W3 = C[:, :, :3] * torso_w
    if not args.no_bones:
        W3 = enforce_bones(W3, lens)
    Ppx = C[:, :, 3:5] * torso_px
    vis_out = np.where(held, VIS_HELD, np.where(interp, VIS_INTERP, vis))
    vis_out = np.nan_to_num(vis_out, nan=VIS_HELD)

    # ---- 6. translation
    T = np.full((N, 3), np.nan)
    for n in np.where(frame_ok)[0]:
        w4 = np.concatenate([W3[n], vis_out[n][:, None]], axis=1)
        i4 = np.concatenate([Ppx[n] / [W, H], np.zeros((NUM_LM, 1)), vis_out[n][:, None]], axis=1)
        t, _ = solve_translation(w4, i4, W, H, f, args.min_vis)
        if t is not None:
            T[n] = t
    tz = T[:, 2:3].copy()
    tz[hampel(tz, hwin, args.outlier_sigmas, MIN_DEPTH_STEP)] = np.nan
    tz, _ = fill_gaps(tz, max_gap)
    tz = smooth_fb(tz, dt, args.depth_cutoff, 0.0, args.d_cutoff)[:, 0]

    cam = np.full((N, NUM_LM, 3), np.nan)
    hip = np.full((N, 3), np.nan)
    cx, cy = W / 2.0, H / 2.0
    for n in np.where(frame_ok & np.isfinite(tz))[0]:
        sel = vis_out[n] > VIS_USABLE
        if sel.sum() < 3:
            continue
        X, Y, Z = W3[n, sel].T
        if np.any(Z + tz[n] <= MIN_DEPTH_STEP):
            continue
        u, v, wt = Ppx[n, sel, 0] - cx, Ppx[n, sel, 1] - cy, vis_out[n, sel]
        tx = np.sum(wt * (u * (Z + tz[n]) - f * X) / f) / wt.sum()   # x/y re-solved with depth fixed
        ty = np.sum(wt * (v * (Z + tz[n]) - f * Y) / f) / wt.sum()
        hip[n] = (tx, ty, tz[n])
        cam[n] = W3[n] + hip[n]

    # ---- stats (confident, untouched joints only, so the comparison is fair)
    keep = valid & ~interp & ~held & np.isfinite(cam[:, :, 0]) & np.isfinite(rawcam[:, :, 0])
    body = slice(FIRST_BODY, NUM_LM)
    j_raw, j_new = jitter(rawcam, keep, torso_w), jitter(cam, keep, torso_w)
    cv_raw = bone_cv(world[:, :, :3], valid)
    cv_new = bone_cv(W3, valid & ~interp & frame_ok[:, None])
    n_body = int(valid[:, body].sum())

    # ---- write
    for n, fr in enumerate(frames):
        for k in ("world", "image", "cam", "hip_cam", "raw_world", "raw_image", "raw_cam", "raw_hip_cam"):
            fr.pop(k, None)
        rw, ri, rc, rh = raw_fields[n]
        if rw is not None:
            fr["raw_world"], fr["raw_image"] = rw, ri
            if rc is not None:
                fr["raw_cam"] = rc
            if rh is not None:
                fr["raw_hip_cam"] = rh
        fr["detected"] = bool(frame_ok[n])
        if frame_ok[n]:
            imz = np.nan_to_num(image[n, :, 2])
            fr["world"] = np.round(np.concatenate([W3[n], vis_out[n][:, None]], axis=1), 4).tolist()
            fr["image"] = np.round(np.concatenate([Ppx[n] / [W, H], imz[:, None], vis_out[n][:, None]], axis=1), 5).tolist()
            if np.isfinite(hip[n, 0]):
                fr["cam"] = np.round(cam[n], 4).tolist()
                fr["hip_cam"] = np.round(hip[n], 4).tolist()
    meta["smoothing"] = {
        "min_vis": args.min_vis, "outlier_window_frames": hwin, "outlier_sigmas": args.outlier_sigmas,
        "max_gap_frames": max_gap, "min_cutoff_hz": args.min_cutoff, "beta": args.beta,
        "d_cutoff_hz": args.d_cutoff, "depth_cutoff_hz": args.depth_cutoff,
        "bones_enforced": not args.no_bones, "torso_length_m": round(torso_w, 4),
        "confidence_codes": {"interpolated": VIS_INTERP, "held": VIS_HELD},
    }
    out = args.output or args.cam_json.with_name(args.cam_json.stem.removesuffix("_cam") + "_smooth.json")
    out.write_text(json.dumps(data, separators=(",", ":")))

    pct = lambda a: 100.0 * a[:, body].sum() / max(n_body, 1)
    print(f"frames: {N}   raw detections: {n_raw_detected}   kept after cleanup: {int(frame_ok.sum())}   (dt = {dt * 1000:.1f} ms)")
    print(f"body joint samples with confidence >= {args.min_vis}: {n_body}")
    print(f"  outliers removed: {pct(flagged & valid):.1f}%   interpolated: {pct(interp):.1f}%   held (no data nearby): {pct(held):.1f}%")
    print(f"jitter (rms accel of joints in camera space): raw {j_raw:.4f} -> smoothed {j_new:.4f}  ({j_raw / max(j_new, 1e-12):.1f}x lower)")
    print(f"limb-length variation (std/mean): raw {100 * cv_raw:.1f}% -> smoothed {100 * cv_new:.1f}%")
    print(f"-> {out}")
    print("Check it in viewer.html with the Raw / Both views: lower jitter is also what over-smoothing looks like.")


if __name__ == "__main__":
    main()
