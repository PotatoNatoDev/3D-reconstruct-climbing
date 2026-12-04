"""Synthetic checks for the Kalman/RTS smoother. Run: python -m tests.test_smooth2d"""

import numpy as np

from smooth2d import fix_swaps, kalman_rts


def make_track(T=600, fps=30.0, seed=0):
    """One joint that holds still, reaches quickly to a new spot, holds, repeats
    (roughly how a climber's hand moves). Units: torso lengths."""
    rng = np.random.default_rng(seed)
    t = np.arange(T) / fps
    true = np.zeros((T, 1, 2))
    pos = np.array([0.0, 0.0])
    k = 0
    while k < T:
        hold = rng.integers(20, 60)
        true[k:k + hold, 0] = pos
        k += hold
        move = rng.integers(6, 15)
        target = pos + rng.normal(0, 0.6, 2)
        s = np.linspace(0, 1, move)[:, None]
        ease = 3 * s**2 - 2 * s**3
        true[k:k + move, 0] = (pos + (target - pos) * ease)[: max(0, min(move, T - k))]
        k += move
        pos = target
    return t, true


def run(z, conf, t, **kw):
    # make_track moves more gently than real climbing, so use a lower q than the
    # default (which is tuned on real footage)
    dt = np.diff(t, prepend=t[0])
    return kalman_rts(z, conf, dt, **{"q": 50.0, **kw})


def test_reduces_noise():
    t, true = make_track()
    rng = np.random.default_rng(1)
    z = true + rng.normal(0, 0.02, true.shape)
    conf = np.full(z.shape[:2], 0.9)
    pos, std, used = run(z, conf, t)
    err_raw = np.linalg.norm(z - true, axis=2).mean()
    err = np.linalg.norm(pos - true, axis=2).mean()
    print(f"noise: raw err {err_raw:.4f}, smoothed {err:.4f}")
    assert err < 0.7 * err_raw
    assert used.mean() > 0.97


def test_rejects_outliers():
    t, true = make_track()
    rng = np.random.default_rng(2)
    z = true + rng.normal(0, 0.02, true.shape)
    bad = rng.choice(len(t), 30, replace=False)
    z[bad] += rng.choice([-1, 1], (30, 1, 2)) * rng.uniform(0.5, 1.0, (30, 1, 2))
    conf = np.full(z.shape[:2], 0.9)
    pos, std, used = run(z, conf, t)
    err_bad = np.linalg.norm(pos[bad] - true[bad], axis=2).mean()
    print(f"outliers: {(~used[bad, 0]).sum()}/30 rejected, error at those frames {err_bad:.4f}")
    assert (~used[bad, 0]).sum() >= 25
    assert err_bad < 0.08


def test_bridges_gap():
    t, true = make_track()
    rng = np.random.default_rng(3)
    z = true + rng.normal(0, 0.02, true.shape)
    conf = np.full(z.shape[:2], 0.9)
    conf[300:315] = 0.0                       # half a second of occlusion
    pos, std, used = run(z, conf, t)
    err = np.linalg.norm(pos[300:315] - true[300:315], axis=2).max()
    print(f"gap: max error {err:.3f}, std mid-gap {std[307, 0]:.3f} vs normal {std[100, 0]:.3f}")
    assert np.isfinite(pos[300:315]).all()
    assert std[307, 0] > 3 * std[100, 0]


def test_low_confidence_is_trusted_less():
    t, true = make_track()
    rng = np.random.default_rng(4)
    z = true + rng.normal(0, 0.02, true.shape)
    conf = np.full(z.shape[:2], 0.9)
    shaky = np.arange(len(t)) % 2 == 0
    z[shaky] += rng.normal(0, 0.08, z[shaky].shape)
    conf[shaky] = 0.35
    pos, _, _ = run(z, conf, t)
    pos_flat, _, _ = run(z, np.full_like(conf, 0.9), t)
    e, e_flat = (np.linalg.norm(p - true, axis=2).mean() for p in (pos, pos_flat))
    print(f"confidence weighting: {e:.4f} vs ignoring confidence {e_flat:.4f}")
    assert e < e_flat


def test_fixes_left_right_swaps():
    t, a = make_track(seed=5)
    _, b = make_track(seed=6)
    true = np.concatenate([a, b + [0.4, 0.0]], axis=1)     # joint 0 = left, 1 = right
    rng = np.random.default_rng(7)
    z = true + rng.normal(0, 0.02, true.shape)
    swap = np.zeros(len(t), bool)
    for start in rng.choice(len(t) - 10, 12, replace=False):
        swap[start:start + rng.integers(1, 6)] = True
    swap &= np.linalg.norm(true[:, 0] - true[:, 1], axis=1) > 0.2   # tell-apart-able only
    z[swap] = z[swap][:, ::-1]
    conf = np.full(z.shape[:2], 0.9)
    swapped = fix_swaps(z, conf > 0, [([0], [1])])
    zf = z.copy()
    zf[swapped[:, 0]] = zf[swapped[:, 0]][:, ::-1]
    pos, _, _ = run(zf, conf, t)
    pos_n, _, _ = run(z, conf, t)
    e, e_n = (np.linalg.norm(p[swap] - true[swap], axis=2).mean() for p in (pos, pos_n))
    print(f"swaps: {swapped[swap, 0].sum()}/{swap.sum()} detected, {swapped[~swap, 0].sum()} false; "
          f"error {e:.3f} vs {e_n:.3f} without")
    assert swapped[swap, 0].mean() > 0.9 and swapped[~swap, 0].sum() <= 2
    assert e < 0.5 * e_n


def test_long_disagreement_defers_to_detector():
    """One unexplained jump followed by a long stretch: don't lock onto the old labels."""
    t, a = make_track(seed=8)
    _, b = make_track(seed=9)
    true = np.concatenate([a, b + [0.4, 0.0]], axis=1)
    z = true + np.random.default_rng(10).normal(0, 0.02, true.shape)
    z[200:] = z[200:][:, ::-1]                  # detector flips once and never flips back
    swapped = fix_swaps(z, np.ones(z.shape[:2], bool), [([0], [1])])
    frac = max(swapped[:200, 0].mean(), swapped[200:, 0].mean())
    print(f"one-off flip: {frac:.0%} of either side overridden")
    assert frac < 0.05


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all passed")
