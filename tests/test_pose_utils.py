"""Unit tests for the climbing logic (no video or YOLO needed).

Run:  python -m pytest tests -v
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pose_utils import ContactDetector, KeypointSmoother, confident_limbs, joint_angle  # noqa: E402

FPS = 30
TORSO = 100.0  # px


def test_joint_angle():
    assert abs(joint_angle((0, 0), (1, 0), (2, 0)) - 180) < 1e-6   # straight arm
    assert abs(joint_angle((0, 1), (0, 0), (1, 0)) - 90) < 1e-6    # right angle
    assert joint_angle(None, (0, 0), (1, 0)) is None


def stepwise_path(holds, move_frames=12, hold_frames=20, jitter=1.5, seed=0):
    """A limb that moves between holds and pauses on each one (with small jitter)."""
    rng = np.random.default_rng(seed)
    pts = []
    for (ax, ay), (bx, by) in zip(holds[:-1], holds[1:]):
        pts += [(ax, ay)] * hold_frames
        pts += [(ax + (bx - ax) * t, ay + (by - ay) * t) for t in np.linspace(0, 1, move_frames)]
    pts += [holds[-1]] * hold_frames
    return [(x + rng.normal(0, jitter), y + rng.normal(0, jitter)) for x, y in pts]


def run(paths):
    det = ContactDetector(fps=FPS)
    n = max(len(p) for p in paths.values())
    for i in range(n):
        limbs = {k: (p[i] if i < len(p) else p[-1]) for k, p in paths.items()}
        det.update(i, limbs, TORSO)
    return det


def test_counts_each_hold_once():
    holds = [(100, 500), (150, 400), (120, 300), (180, 200)]
    det = run({"left_hand": stepwise_path(holds)})
    assert det.hand_moves == len(holds)
    assert [c.move_number for c in det.contacts] == [1, 2, 3, 4]


def test_hands_and_feet_counted_separately():
    det = run({
        "right_hand": stepwise_path([(300, 300), (320, 200)], seed=1),
        "left_foot": stepwise_path([(250, 700), (260, 620), (240, 540)], seed=2),
    })
    assert det.hand_moves == 2
    assert det.foot_moves == 3


def test_small_readjustment_is_not_a_new_hold():
    # hand shifts 15 px (0.15 x torso) on the same hold -> still one contact
    det = run({"left_hand": stepwise_path([(100, 100), (115, 100)])})
    assert det.hand_moves == 1


def test_constant_motion_never_plants():
    path = [(100 + 8 * i, 500 - 6 * i) for i in range(60)]   # always moving
    det = run({"left_hand": path})
    assert det.hand_moves == 0


def test_smoother_holds_briefly_then_drops():
    sm = KeypointSmoother(hold_frames=3)
    xy = [[10.0, 10.0]] * 17
    sm.update(xy, [0.9] * 17)
    for _ in range(3):
        out = sm.update(xy, [0.0] * 17)
        assert out[0] is not None        # held through short dropouts
    out = sm.update(xy, [0.0] * 17)
    assert out[0] is None                # then forgotten


def test_left_right_flip_is_undone():
    left, right = {5, 7, 9, 11, 13, 15}, {6, 8, 10, 12, 14, 16}
    xy = [[100.0 if i in left else 200.0 if i in right else 150.0, 20.0 * i] for i in range(17)]
    flipped = list(xy)
    for l in left:
        flipped[l], flipped[l + 1] = xy[l + 1], xy[l]
    sm = KeypointSmoother()
    sm.update(xy, [0.9] * 17)
    out = sm.update(flipped, [0.9] * 17)       # YOLO mixes up the sides for one frame
    assert out[9][0] == 100 and out[10][0] == 200


def test_unsure_limbs_are_hidden():
    conf = [0.9] * 17
    conf[9] = 0.5                               # left wrist
    limbs = {"left_hand": (1, 1), "right_hand": (2, 2), "left_foot": (3, 3), "right_foot": (4, 4)}
    out = confident_limbs(limbs, conf)
    assert out["left_hand"] is None and out["right_hand"] == (2, 2)
