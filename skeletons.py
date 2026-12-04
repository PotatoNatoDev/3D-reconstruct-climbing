"""Keypoint layouts for the supported 2D detectors.

Each layout gives joint names, the bones to draw, which joints are the hands/feet
(contact points for hold detection later) and which joints define the torso
(used to measure how big the climber is in pixels).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Skeleton:
    name: str
    joints: list[str]
    edges: list[tuple[int, int]]
    draw: list[int]            # joints worth drawing (face points are skipped)
    torso: list[tuple[int, int]]  # (shoulder, hip) pairs, for the body scale
    contacts: dict[str, list[int]]  # limb -> joints that touch holds
    swaps: list[tuple[list[int], list[int]]]  # (left limb, right limb) the detector may mix up

    def index(self, name: str) -> int:
        return self.joints.index(name)


# --------------------------------------------------------------- COCO-WholeBody (133)
# Order used by rtmlib's Wholebody (RTMW / DWPose): 17 body, 6 feet, 68 face,
# 21 left hand, 21 right hand. "left" is the climber's left.

_COCO_BODY = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
_COCO_FEET = [
    "left_big_toe", "left_small_toe", "left_heel",
    "right_big_toe", "right_small_toe", "right_heel",
]
_HAND = ["wrist"] + [f"{f}{i}" for f in ("thumb", "index", "middle", "ring", "pinky") for i in range(1, 5)]

_WB_JOINTS = (
    _COCO_BODY + _COCO_FEET + [f"face{i}" for i in range(68)]
    + [f"left_hand_{h}" for h in _HAND] + [f"right_hand_{h}" for h in _HAND]
)
_LH, _RH = 91, 112


def _hand_edges(base: int, wrist: int) -> list[tuple[int, int]]:
    edges = [(wrist, base)]
    for finger in range(5):
        prev = base
        for j in range(4):
            cur = base + 1 + finger * 4 + j
            edges.append((prev, cur))
            prev = cur
    return edges


WHOLEBODY = Skeleton(
    name="coco_wholebody",
    joints=_WB_JOINTS,
    edges=[
        (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
        (5, 11), (6, 12), (11, 12),
        (11, 13), (13, 15), (12, 14), (14, 16),
        (0, 1), (0, 2), (1, 3), (2, 4),
        (15, 17), (15, 18), (15, 19), (17, 18),
        (16, 20), (16, 21), (16, 22), (20, 21),
    ] + _hand_edges(_LH, 9) + _hand_edges(_RH, 10),
    draw=list(range(0, 23)) + list(range(_LH, 133)),
    torso=[(5, 11), (6, 12)],
    contacts={
        "left_hand": [9] + [_LH + 5, _LH + 9, _LH + 13],     # wrist + finger bases
        "right_hand": [10] + [_RH + 5, _RH + 9, _RH + 13],
        "left_foot": [15, 17, 18, 19],
        "right_foot": [16, 20, 21, 22],
    },
    swaps=[
        ([7, 9] + list(range(_LH, _LH + 21)), [8, 10] + list(range(_RH, _RH + 21))),  # arms
        ([13, 15, 17, 18, 19], [14, 16, 20, 21, 22]),                                # legs
    ],
)


SKELETONS = {s.name: s for s in (WHOLEBODY,)}
