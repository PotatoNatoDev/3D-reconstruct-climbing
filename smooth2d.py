#!/usr/bin/env python3
"""Kalman filter + RTS smoother for 2D keypoint tracks.

    python smooth2d.py climb_kp2d.npz            # -> climb_kp2d_smooth.npz
    python smooth2d.py climb_kp2d.npz --q 500    # follow fast moves more closely

Model, per joint and per image axis (x and y are independent):
    state        [position, velocity]
    predict      constant velocity; the unknown acceleration is white noise of
                 spectral density --q. This is the "predict the next pose" step.
    measurement  the detector's position, with std  --sigma / confidence.
                 Confident detections pull hard, shaky ones barely move the track,
                 and below --min-conf they are ignored (the track coasts).
    gating       a measurement too far from the prediction (Mahalanobis distance,
                 --gate) is rejected as an outlier, e.g. a left/right swap or a
                 limb snapping onto the wrong body part. If the detector insists
                 for --reinit-sec, the track jumps to it instead.
    left/right   before filtering, a Viterbi pass per limb pair finds frames where
                 the detector swapped left and right limbs (sudden jumps that undo
                 each other), and swaps them back. See fix_swaps.
    smoothing    after the forward pass, a Rauch-Tung-Striebel backward pass makes
                 every frame use past AND future frames. No lag, and gaps are
                 bridged with a smooth curve rather than a straight line.

Distances are in "torso lengths" (median shoulder-to-hip distance in pixels), so the
settings work whether the climber is near or far from the camera.

The output keeps the posterior std (uncertainty, pixels) per joint and frame. Joints
whose std exceeds --max-std torso lengths (long gaps) are set to NaN.
"""

import argparse
from pathlib import Path

import numpy as np

import track_io


def body_scale(kpts, scores, skel, min_conf=0.5):
    """Median shoulder-hip distance in pixels."""
    lengths = []
    for a, b in skel.torso:
        ok = (scores[:, a] >= min_conf) & (scores[:, b] >= min_conf)
        lengths.append(np.linalg.norm(kpts[ok, a] - kpts[ok, b], axis=1))
    lengths = np.concatenate(lengths)
    if len(lengths) < 5:
        raise SystemExit("Could not measure the body size: too few confident torso detections.")
    return float(np.median(lengths))


def fix_swaps(z, valid, groups, step=0.1, cap=40.0, prior=5.0):
    """Find frames where the detector mixed up left and right, per limb pair.

    A 2-state Viterbi per group (state 1 = this frame's left/right labels are swapped):
      - continuity: going from frame to frame, each joint's jump costs
        min((distance / step)^2, cap), averaged over the joints seen in both frames.
        The cap matters: any jump of more than ~half a torso in one frame is equally
        impossible, and without it a huge jump would be "explained away" by
        overriding the detector for many frames;
      - prior: every swapped frame costs `prior`, because the detector is usually right.
    So a run of swapped frames bracketed by two jumps is corrected if it is shorter than
    about 2 * cap / prior frames (16 by default). A one-off flip that the detector keeps
    is left alone.

    z (T, K, 2) torso lengths, valid (T, K). Returns swapped (T, len(groups)) bool.
    """
    T = len(z)
    out = np.zeros((T, len(groups)), bool)
    for g, (A, B) in enumerate(groups):
        A, B = np.asarray(A), np.asarray(B)
        rows = np.flatnonzero(valid[:, A].any(axis=1) & valid[:, B].any(axis=1))
        if len(rows) < 2:
            continue
        # labelled[s] = the group's (left, right) detections under state s
        zA, zB = z[rows][:, A], z[rows][:, B]
        vA, vB = valid[rows][:, A], valid[rows][:, B]
        labelled = [(zA, zB, vA, vB), (zB, zA, vB, vA)]

        def jump(prev, cur, i):
            """mean squared jump from row i-1 under labels `prev` to row i under `cur`"""
            pa, pb, pva, pvb = (x[i - 1] for x in labelled[prev])
            ca, cb, cva, cvb = (x[i] for x in labelled[cur])
            da = ((ca - pa) ** 2).sum(axis=1)[pva & cva]
            db = ((cb - pb) ** 2).sum(axis=1)[pvb & cvb]
            d = np.minimum(np.concatenate([da, db]) / step**2, cap)
            return d.mean() if len(d) else 0.0

        n = len(rows)
        cost = np.array([0.0, prior])
        back = np.zeros((n, 2), int)
        for i in range(1, n):
            new = np.empty(2)
            for cur in (0, 1):
                c = [cost[prev] + jump(prev, cur, i) for prev in (0, 1)]
                back[i, cur] = int(np.argmin(c))
                new[cur] = min(c) + prior * cur
            cost = new
        state = np.zeros(n, int)
        state[-1] = int(np.argmin(cost))
        for i in range(n - 1, 0, -1):
            state[i - 1] = back[i, state[i]]
        out[rows, g] = state.astype(bool)
    return out


def kalman_rts(z, conf, dt, q=200.0, sigma=0.02, min_conf=0.3, gate=16.0, reinit_steps=10,
               v0=2.0):
    """Smooth tracks z (T, K, 2) with confidences conf (T, K) in [0, 1].

    Units: z in torso lengths, dt (T,) seconds between row t-1 and t (dt[0] unused).
    Returns smoothed positions (T, K, 2), position std (T, K), accepted mask (T, K).

    x and y share the same dynamics and the same measurement noise, so they share one
    2x2 covariance per joint; only the means differ.
    """
    T, K, _ = z.shape
    valid = (conf >= min_conf) & np.isfinite(z).all(axis=2)
    R = (sigma / np.maximum(conf, min_conf)) ** 2                       # (T, K)
    z = np.where(valid[..., None], z, 0.0)

    m = np.zeros((K, 2, 2))      # joint, axis, [pos, vel]
    P = np.zeros((K, 2, 2))
    started = np.zeros(K, bool)
    rejects = np.zeros(K, int)

    m_f = np.zeros((T, K, 2, 2)); P_f = np.zeros((T, K, 2, 2))
    m_p = np.zeros((T, K, 2, 2)); P_p = np.zeros((T, K, 2, 2))
    used = np.zeros((T, K), bool)
    big = 1e6

    for t in range(T):
        # ---- predict
        if t > 0:
            h = dt[t]
            F = np.array([[1.0, h], [0.0, 1.0]])
            Q = q * np.array([[h**3 / 3, h**2 / 2], [h**2 / 2, h]])
            m = m @ F.T
            P = F @ P @ F.T + Q
        # joints that have never been seen are idle until their first measurement
        P[~started] = np.diag([big, big])
        m_p[t], P_p[t] = m, P.copy()

        # ---- start new tracks / re-initialise tracks the detector disagrees with
        S = P[:, 0, 0] + R[t]
        nu = np.where(valid[t, :, None], z[t] - m[:, :, 0], 0.0)
        d2 = (nu**2).sum(axis=1) / S
        accept = valid[t] & started & (d2 <= gate)
        reject = valid[t] & started & (d2 > gate)
        rejects = np.where(reject, rejects + 1, np.where(accept, 0, rejects))
        restart = valid[t] & (~started | (rejects >= reinit_steps))
        if restart.any():
            m[restart, :, 0] = z[t, restart]
            m[restart, :, 1] = 0.0
            P[restart] = 0.0
            P[restart, 0, 0] = R[t, restart]
            P[restart, 1, 1] = v0**2
            # decouple the backward pass across the jump
            P_p[t, restart] += np.diag([big, big])
            started |= restart
            rejects[restart] = 0
            used[t, restart] = True

        # ---- update
        if accept.any():
            a = accept
            Kg = P[a, :, 0] / S[a, None]                                   # (n, 2) gain
            m[a] += Kg[:, None, :] * nu[a][:, :, None]
            P[a] -= Kg[:, :, None] * P[a, 0, :][:, None, :]
            used[t, a] = True

        m_f[t], P_f[t] = m, P

    # ---- RTS backward pass
    m_s = m_f.copy(); P_s = P_f.copy()
    for t in range(T - 2, -1, -1):
        h = dt[t + 1]
        F = np.array([[1.0, h], [0.0, 1.0]])
        G = P_f[t] @ F.T @ np.linalg.inv(P_p[t + 1])                       # (K, 2, 2)
        m_s[t] = m_f[t] + np.einsum("kij,kaj->kai", G, m_s[t + 1] - m_p[t + 1])
        P_s[t] = P_f[t] + G @ (P_s[t + 1] - P_p[t + 1]) @ np.swapaxes(G, 1, 2)

    pos = m_s[..., 0]                                                       # (T, K, 2)
    std = np.sqrt(np.maximum(P_s[:, :, 0, 0], 0))
    never = ~valid.any(axis=0)
    pos[:, never] = np.nan
    std[:, never] = np.inf
    return pos, std, used


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="*_kp2d.npz from detect.py")
    ap.add_argument("-o", "--output", type=Path)
    ap.add_argument("--q", type=float, default=200.0,
                    help="acceleration noise, torso^2/s^3. Higher = follows fast moves, less smoothing")
    ap.add_argument("--sigma", type=float, default=0.02,
                    help="detector noise at full confidence, torso lengths (default 0.02)")
    ap.add_argument("--min-conf", type=float, default=0.3, help="ignore detections below this confidence")
    ap.add_argument("--gate", type=float, default=16.0,
                    help="outlier gate, squared Mahalanobis distance (2 dof; 16 ~ 99.97%%)")
    ap.add_argument("--reinit-sec", type=float, default=0.3,
                    help="jump to the detector after it disagrees this long")
    ap.add_argument("--swap-prior", type=float, default=5.0,
                    help="cost per frame of overriding the detector's left/right labels. "
                         "Lower = corrects longer mix-ups (and risks false ones)")
    ap.add_argument("--max-std", type=float, default=0.25,
                    help="blank out joints less certain than this, torso lengths")
    args = ap.parse_args()

    d = track_io.load(args.input)
    skel = track_io.skeleton_of(d)
    kpts, scores = d["kpts"].astype(np.float64), d["scores"].astype(np.float64)
    conf = np.clip(scores, 0.0, 1.0)

    scale = body_scale(kpts, conf, skel)
    t = d["frames"] / d["fps"]
    dt = np.diff(t, prepend=t[0])
    reinit_steps = max(1, round(args.reinit_sec / np.median(dt[1:])))

    # 1. undo left/right mix-ups; the filter then sees the corrected measurements
    valid = (conf >= args.min_conf) & np.isfinite(kpts).all(axis=2)
    swapped = fix_swaps(kpts / scale, valid, skel.swaps, prior=args.swap_prior)
    meas, meas_s = kpts.copy(), scores.copy()
    for g, (A, B) in enumerate(skel.swaps):
        rows = np.flatnonzero(swapped[:, g])[:, None]
        for arr in (meas, meas_s):
            arr[rows, A], arr[rows, B] = arr[rows, B], arr[rows, A]

    # 2. Kalman filter + RTS smoother
    pos, std, used = kalman_rts(meas / scale, np.clip(meas_s, 0.0, 1.0), dt, q=args.q, sigma=args.sigma,
                                min_conf=args.min_conf, gate=args.gate, reinit_steps=reinit_steps)
    pos[std > args.max_std] = np.nan
    pos, std = pos * scale, std * scale

    out = args.output or args.input.with_name(args.input.stem + "_smooth.npz")
    meta = {k: d[k] for k in track_io.META_KEYS}
    track_io.save(out, kpts=pos.astype(np.float32), scores=scores.astype(np.float32), frames=d["frames"],
            raw_kpts=d["kpts"], raw_scores=d["scores"], std=std.astype(np.float32), used=used,
            swapped=swapped, meas_kpts=meas.astype(np.float32), meas_scores=meas_s.astype(np.float32),
            **meta)

    # ---- report (drawn joints only, i.e. body + hands + feet)
    j = skel.draw
    valid = (np.clip(meas_s[:, j], 0, 1) >= args.min_conf) & np.isfinite(meas[:, j]).all(axis=2)
    acc = used[:, j] & valid
    resid = np.linalg.norm(pos[:, j] - meas[:, j], axis=2)[acc]
    jump = np.linalg.norm(np.diff(kpts[:, j], axis=0), axis=2)
    jump_s = np.linalg.norm(np.diff(pos[:, j], axis=0), axis=2)
    print(f"Body scale: {scale:.0f} px per torso length")
    print(f"Measurements: {valid.mean():.1%} usable, {acc.sum() / max(valid.sum(), 1):.1%} of those accepted "
          f"({(valid & ~used[:, j]).sum()} rejected as outliers)")
    print(f"Left/right swaps fixed: {swapped.any(axis=1).sum()} frames")
    print(f"Residual (smoothed - detected): median {np.median(resid):.1f} px, 95th pct {np.percentile(resid, 95):.1f} px")
    print(f"Frame-to-frame jitter, 95th pct: raw {np.nanpercentile(jump, 95):.1f} px -> smoothed {np.nanpercentile(jump_s, 95):.1f} px")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
