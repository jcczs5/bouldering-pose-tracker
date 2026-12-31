"""
Pose helpers for climbing analysis (pure Python + numpy, no YOLO needed, so
it's easy to unit test).

YOLO pose returns 17 COCO keypoints per person:
    0 nose  1 l_eye  2 r_eye  3 l_ear  4 r_ear
    5 l_shoulder  6 r_shoulder  7 l_elbow  8 r_elbow  9 l_wrist  10 r_wrist
    11 l_hip  12 r_hip  13 l_knee  14 r_knee  15 l_ankle  16 r_ankle
"""
import math
from dataclasses import dataclass, field

import numpy as np

NOSE, L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI = 0, 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 11, 12, 13, 14, 15, 16

# Skeleton edges and which side they belong to (for colouring)
SKELETON = [
    ((L_SHO, R_SHO), "torso"), ((L_HIP, R_HIP), "torso"),
    ((L_SHO, L_HIP), "torso"), ((R_SHO, R_HIP), "torso"),
    ((L_SHO, L_ELB), "left"), ((L_ELB, L_WRI), "left"),
    ((R_SHO, R_ELB), "right"), ((R_ELB, R_WRI), "right"),
    ((L_HIP, L_KNEE), "left"), ((L_KNEE, L_ANK), "left"),
    ((R_HIP, R_KNEE), "right"), ((R_KNEE, R_ANK), "right"),
]

# (left, right) index pairs, used to undo left/right mix-ups
LR_PAIRS = ((L_SHO, R_SHO), (L_ELB, R_ELB), (L_WRI, R_WRI), (L_HIP, R_HIP), (L_KNEE, R_KNEE), (L_ANK, R_ANK))

LIMBS = ("left_hand", "right_hand", "left_foot", "right_foot")


def joint_angle(a, b, c):
    """Angle ABC in degrees (e.g. shoulder-elbow-wrist = elbow angle). None if any point missing."""
    if a is None or b is None or c is None:
        return None
    v1 = np.asarray(a, float) - np.asarray(b, float)
    v2 = np.asarray(c, float) - np.asarray(b, float)
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n < 1e-6:
        return None
    return math.degrees(math.acos(np.clip(np.dot(v1, v2) / n, -1.0, 1.0)))


def midpoint(p, q):
    if p is None or q is None:
        return p if q is None else q
    return ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)


class KeypointSmoother:
    """Exponential moving average per keypoint. Keeps a joint for a few frames
    when YOLO briefly loses it, to stop the skeleton flickering.

    From behind, YOLO sometimes labels the whole body the wrong way round for a
    few frames (left arm called right, and so on). That would look like both
    hands jumping to new holds, so it is undone here."""

    def __init__(self, alpha=0.55, conf_thresh=0.4, hold_frames=6):
        self.alpha, self.conf_thresh, self.hold_frames = alpha, conf_thresh, hold_frames
        self.state = [None] * 17
        self.missing = [0] * 17
        self.conf = [0.0] * 17      # confidences of the last frame, after any left/right fix

    def is_flipped(self, xy, conf):
        """True if swapping left and right matches the previous frame much better."""
        same = swapped = 0.0
        for l, r in LR_PAIRS:
            sl, sr = self.state[l], self.state[r]
            if sl is None or sr is None or min(conf[l], conf[r]) < self.conf_thresh:
                continue
            same += math.dist(xy[l], sl) + math.dist(xy[r], sr)
            swapped += math.dist(xy[l], sr) + math.dist(xy[r], sl)
        return swapped < 0.5 * same

    def update(self, xy, conf):
        xy, conf = list(xy), list(conf)
        if self.is_flipped(xy, conf):
            for l, r in LR_PAIRS:
                xy[l], xy[r] = xy[r], xy[l]
                conf[l], conf[r] = conf[r], conf[l]
        self.conf = conf
        out = []
        for i in range(17):
            if conf[i] >= self.conf_thresh:
                p = (float(xy[i][0]), float(xy[i][1]))
                s = self.state[i]
                self.state[i] = p if s is None else (s[0] + self.alpha * (p[0] - s[0]),
                                                     s[1] + self.alpha * (p[1] - s[1]))
                self.missing[i] = 0
            else:
                self.missing[i] += 1
                if self.missing[i] > self.hold_frames:
                    self.state[i] = None
            out.append(self.state[i])
        return out


def limb_points(kp):
    """Estimate hand and foot positions. The hand sits a bit past the wrist
    along the forearm, so we extrapolate from elbow -> wrist."""
    def hand(elb, wri):
        if wri is None:
            return None
        if elb is None:
            return wri
        return (wri[0] + 0.25 * (wri[0] - elb[0]), wri[1] + 0.25 * (wri[1] - elb[1]))

    return {
        "left_hand": hand(kp[L_ELB], kp[L_WRI]),
        "right_hand": hand(kp[R_ELB], kp[R_WRI]),
        "left_foot": kp[L_ANK],
        "right_foot": kp[R_ANK],
    }


def confident_limbs(limbs, conf, min_conf=0.65):
    """Hide limbs YOLO is unsure about, e.g. a hand behind the head. Its guess
    drifts around and would be counted as extra holds."""
    joint = {"left_hand": L_WRI, "right_hand": R_WRI, "left_foot": L_ANK, "right_foot": R_ANK}
    return {limb: p if conf[joint[limb]] >= min_conf else None for limb, p in limbs.items()}


def body_center(kp):
    """Rough centre of mass: 60% hip midpoint + 40% shoulder midpoint."""
    hips, shoulders = midpoint(kp[L_HIP], kp[R_HIP]), midpoint(kp[L_SHO], kp[R_SHO])
    if hips is None or shoulders is None:
        return hips or shoulders
    return (0.6 * hips[0] + 0.4 * shoulders[0], 0.6 * hips[1] + 0.4 * shoulders[1])


def torso_length(kp):
    hips, shoulders = midpoint(kp[L_HIP], kp[R_HIP]), midpoint(kp[L_SHO], kp[R_SHO])
    if hips is None or shoulders is None:
        return None
    return math.dist(hips, shoulders)


@dataclass
class Contact:
    frame: int
    time_s: float
    limb: str
    x: float
    y: float
    move_number: int = 0  # numbering for hands (the "moves"), 0 for feet


@dataclass
class ContactDetector:
    """
    Detects when a hand or foot grabs/steps on a hold.

    A limb is "planted" when it has stayed within `still_radius` (a fraction of
    torso length, so it works at any zoom) for `still_frames` frames. A new
    contact is recorded when it plants somewhere at least `new_hold_radius` away
    from where that limb was last planted. Assumes a static camera.
    """
    fps: float = 30.0
    still_time: float = 0.35         # seconds a limb must stay still
    still_radius: float = 0.12       # x torso length
    new_hold_radius: float = 0.35    # x torso length
    contacts: list = field(default_factory=list)

    def __post_init__(self):
        self.still_frames = max(3, int(round(self.still_time * self.fps)))
        self.history = {l: [] for l in LIMBS}
        self.planted = {l: False for l in LIMBS}
        self.last_contact = {l: None for l in LIMBS}
        self.hand_moves = 0

    def update(self, frame_idx, limbs, torso_px):
        """Feed one frame of limb positions. Returns the list of new contacts."""
        new = []
        if not torso_px:
            return new
        for limb in LIMBS:
            p = limbs.get(limb)
            hist = self.history[limb]
            if p is None:
                hist.clear()
                self.planted[limb] = False
                continue
            hist.append(p)
            if len(hist) > self.still_frames:
                hist.pop(0)
            if len(hist) < self.still_frames:
                continue
            cx = sum(q[0] for q in hist) / len(hist)
            cy = sum(q[1] for q in hist) / len(hist)
            spread = max(math.dist((cx, cy), q) for q in hist)
            still = spread < self.still_radius * torso_px

            if still and not self.planted[limb]:
                self.planted[limb] = True
                last = self.last_contact[limb]
                if last is None or math.dist(last, (cx, cy)) > self.new_hold_radius * torso_px:
                    c = Contact(frame_idx, frame_idx / self.fps, limb, cx, cy)
                    if limb.endswith("hand"):
                        self.hand_moves += 1
                        c.move_number = self.hand_moves
                    self.contacts.append(c)
                    new.append(c)
                    self.last_contact[limb] = (cx, cy)
            elif not still and spread > 2 * self.still_radius * torso_px:
                self.planted[limb] = False   # hysteresis: must clearly move before re-planting
        return new

    @property
    def foot_moves(self):
        return sum(1 for c in self.contacts if c.limb.endswith("foot"))
