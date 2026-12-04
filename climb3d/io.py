"""Shared on-disk format for 2D keypoint tracks (.npz).

Arrays:
    kpts    (T, K, 2) float32  pixel coordinates, NaN where missing
    scores  (T, K)    float32  detector confidence in [0, 1], 0 where missing
    frames  (T,)      int32    source video frame index of each row
Metadata (scalars): video, fps, width, height, skeleton, detector, stride
Smoothed files add:
    raw_kpts, raw_scores  the detector output the smoother started from
    std     (T, K)    float32  posterior std dev in pixels (uncertainty)
    used    (T, K)    bool     measurement was accepted by the filter
"""

from pathlib import Path

import numpy as np

from .skeletons import SKELETONS, Skeleton

META_KEYS = ("video", "fps", "width", "height", "skeleton", "detector", "stride")


def save(path: Path, **arrays) -> None:
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in arrays.items()})


def load(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    for k in META_KEYS:
        if k in d:
            d[k] = d[k].item()
    return d


def skeleton_of(d: dict) -> Skeleton:
    return SKELETONS[d["skeleton"]]
