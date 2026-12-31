#!/usr/bin/env python3
"""
Bouldering pose analyzer.

Give it a climbing video (static camera, e.g. phone on a tripod) and it
outputs:

  * climb_overlay.mp4 - your glowing skeleton, hand/foot trails, body-centre
                        path, every hold you grab (numbered as moves), elbow
                        angles and a live stats panel
  * beta_map.png      - one image of the whole climb: the wall with you removed,
                        your path, and every hand/foot hold in order
  * contacts.csv      - each hold contact (time, limb, position, move number)
  * stats.json        - climb time, moves, height gained, straight-arm %, ...

Usage:
    python climb_analyzer.py --source my_climb.mp4
    python climb_analyzer.py --source my_climb.mp4 --layout overlay   # 9:16 Shorts/Reels style
    python climb_analyzer.py --source 0 --show                        # webcam, live
"""
import argparse
import csv
import json
import math
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from pose_utils import (L_ELB, L_SHO, L_WRI, LIMBS, NOSE, R_ELB, R_SHO, R_WRI, SKELETON,
                        ContactDetector, KeypointSmoother, body_center, confident_limbs,
                        joint_angle, limb_points, torso_length)

# ---- colours (BGR) ---------------------------------------------------------
SIDE_COLOR = {"left": (255, 230, 40), "right": (230, 60, 255), "torso": (255, 255, 255)}
LIMB_COLOR = {"left_hand": (255, 230, 40), "right_hand": (230, 60, 255),
              "left_foot": (40, 200, 255), "right_foot": (90, 255, 130)}
LIMB_LABEL = {"left_hand": "LH", "right_hand": "RH", "left_foot": "LF", "right_foot": "RF"}
ACCENT = (40, 200, 255)
PANEL_BG = (22, 20, 18)
FONT = cv2.FONT_HERSHEY_DUPLEX
STRAIGHT_ARM_DEG = 150


def pt(p):
    return int(round(p[0])), int(round(p[1]))


def turbo(t):
    """Map 0..1 to a colour along the TURBO colormap (blue -> red)."""
    v = np.uint8([[int(np.clip(t, 0, 1) * 255)]])
    return tuple(int(c) for c in cv2.applyColorMap(v, cv2.COLORMAP_TURBO)[0, 0])


def add_glow(img, glow, strength=1.0):
    """Cheap bloom: blur the glow layer at quarter size and add it back."""
    h, w = img.shape[:2]
    small = cv2.resize(glow, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 4)
    big = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.addWeighted(img, 1.0, big, strength, 0)


def text(img, s, org, scale, color, thick=1, shadow=True):
    if shadow:
        cv2.putText(img, s, (org[0] + 2, org[1] + 2), FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def fmt_time(t):
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


# =========================================================================== #
class ClimbAnalyzer:
    def __init__(self, fps, args):
        self.fps, self.args = fps, args
        self.smoother = KeypointSmoother()
        self.contacts = ContactDetector(fps=fps)
        self.trails = {l: deque(maxlen=int(fps * 0.8)) for l in LIMBS}
        self.center_path = []          # (frame, x, y)
        self.torso_samples = []
        self.elbow_stats = []          # angles of arms with known elbow angle
        self.height_profile = deque(maxlen=240)
        self.pulses = []               # (contact, frames_left) for ring animation
        self.toast = None              # (text, frames_left)
        self.locked_id = None
        self.first_frame = self.last_frame = None
        self.bg_samples = []

    # ------------------------------------------------------------------ #
    def pick_climber(self, result):
        """Follow one person: keep the tracked ID, else take the biggest box."""
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return None
        areas = ((boxes.xyxy[:, 2] - boxes.xyxy[:, 0]) * (boxes.xyxy[:, 3] - boxes.xyxy[:, 1])).tolist()
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(areas)
        if self.locked_id is not None and self.locked_id in ids:
            return ids.index(self.locked_id)
        idx = int(np.argmax(areas))
        self.locked_id = ids[idx]
        return idx

    # ------------------------------------------------------------------ #
    def process(self, frame, frame_idx, result):
        a = self.args
        if frame_idx % max(1, int(self.fps)) == 0 and len(self.bg_samples) < 40:
            self.bg_samples.append(frame.copy())      # for the climber-free beta map background

        idx = self.pick_climber(result)
        kp = None
        if idx is not None and result.keypoints is not None:
            kp = self.smoother.update(result.keypoints.xy[idx].tolist(), result.keypoints.conf[idx].tolist())

        vis = cv2.convertScaleAbs(frame, alpha=a.dim, beta=0)    # darken a bit so neon pops
        glow = np.zeros_like(vis)
        new_contacts, angles = [], {}

        if kp is not None:
            if self.first_frame is None:
                self.first_frame = frame_idx
            self.last_frame = frame_idx
            torso = torso_length(kp)
            if torso:
                self.torso_samples.append(torso)
            limbs = limb_points(kp)
            center = body_center(kp)
            new_contacts = self.contacts.update(frame_idx, confident_limbs(limbs, self.smoother.conf), torso)
            for c in new_contacts:
                self.pulses.append([c, 18])
                if c.move_number:
                    self.toast = [f"MOVE {c.move_number}", int(self.fps * 0.8)]

            for limb, p in limbs.items():
                if p is not None:
                    self.trails[limb].append(p)
            if center is not None:
                self.center_path.append((frame_idx, *center))
                self.height_profile.append(center[1])

            angles["L"] = joint_angle(kp[L_SHO], kp[L_ELB], kp[L_WRI])
            angles["R"] = joint_angle(kp[R_SHO], kp[R_ELB], kp[R_WRI])
            self.elbow_stats += [v for v in angles.values() if v is not None]

            self.draw_center_path(vis, glow)
            self.draw_trails(vis, glow)
            self.draw_skeleton(vis, glow, kp, torso)
            self.draw_angles(vis, kp, angles)

        self.draw_contacts(vis, glow)
        vis = add_glow(vis, glow, 1.1)
        self.draw_toast(vis)

        if a.layout == "side":
            return np.hstack([vis, self.side_panel(vis.shape[0], frame_idx, angles)])
        self.overlay_card(vis, frame_idx, angles)
        return vis

    # ---------------------------------------------------------- drawing ---
    def draw_skeleton(self, vis, glow, kp, torso):
        th = max(2, int(vis.shape[0] / 300))
        for (i, j), side in SKELETON:
            if kp[i] is not None and kp[j] is not None:
                cv2.line(glow, pt(kp[i]), pt(kp[j]), SIDE_COLOR[side], th * 4, cv2.LINE_AA)
                cv2.line(vis, pt(kp[i]), pt(kp[j]), SIDE_COLOR[side], th, cv2.LINE_AA)
        if kp[NOSE] is not None and torso:
            r = int(torso * 0.22)
            cv2.circle(glow, pt(kp[NOSE]), r, (255, 255, 255), th * 3, cv2.LINE_AA)
            cv2.circle(vis, pt(kp[NOSE]), r, (255, 255, 255), th, cv2.LINE_AA)
        for i in range(5, 17):
            if kp[i] is not None:
                cv2.circle(vis, pt(kp[i]), th + 3, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(vis, pt(kp[i]), th + 3, (0, 0, 0), 1, cv2.LINE_AA)

    def draw_trails(self, vis, glow):
        th = max(2, int(vis.shape[0] / 260))
        for limb, trail in self.trails.items():
            pts = list(trail)
            n = len(pts)
            for k in range(1, n):
                f = k / n                                # 0 = oldest, 1 = newest
                col = tuple(int(c * f) for c in LIMB_COLOR[limb])
                cv2.line(glow, pt(pts[k - 1]), pt(pts[k]), col, int(th * 3 * f) + 1, cv2.LINE_AA)
                cv2.line(vis, pt(pts[k - 1]), pt(pts[k]), col, max(1, int(th * f)), cv2.LINE_AA)

    def draw_center_path(self, vis, glow):
        if len(self.center_path) < 2:
            return
        th = max(2, int(vis.shape[0] / 360))
        path = self.center_path
        step = max(1, len(path) // 400)
        pts = path[::step] + [path[-1]]
        for k in range(1, len(pts)):
            col = turbo(k / len(pts))
            cv2.line(vis, pt(pts[k - 1][1:]), pt(pts[k][1:]), col, th, cv2.LINE_AA)
        c = pt(path[-1][1:])
        cv2.circle(glow, c, th * 5, ACCENT, -1, cv2.LINE_AA)
        cv2.circle(vis, c, th * 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.drawMarker(vis, c, ACCENT, cv2.MARKER_CROSS, th * 9, 1, cv2.LINE_AA)

    def draw_angles(self, vis, kp, angles):
        s = vis.shape[0] / 900
        for side, elb in (("L", L_ELB), ("R", R_ELB)):
            ang = angles.get(side)
            if ang is None or kp[elb] is None:
                continue
            col = (90, 255, 130) if ang >= STRAIGHT_ARM_DEG else (40, 160, 255)
            x, y = pt(kp[elb])
            text(vis, f"{ang:.0f}", (x + 10, y - 10), 0.6 * s + 0.2, col, 1)

    def draw_contacts(self, vis, glow):
        h = vis.shape[0]
        r = max(8, int(h / 70))
        for c in self.contacts.contacts:
            col = LIMB_COLOR[c.limb]
            p = pt((c.x, c.y))
            if c.limb.endswith("hand"):
                cv2.circle(vis, p, r, col, 2, cv2.LINE_AA)
                text(vis, str(c.move_number), (p[0] - r // 2, p[1] + r // 2), r / 22, (255, 255, 255), 1)
            else:
                cv2.rectangle(vis, (p[0] - r + 3, p[1] - r + 3), (p[0] + r - 3, p[1] + r - 3), col, 2, cv2.LINE_AA)
        for pulse in self.pulses:                     # expanding ring on each new grab
            c, left = pulse
            prog = 1 - left / 18
            cv2.circle(glow, pt((c.x, c.y)), int(r * (1 + 2.5 * prog)), LIMB_COLOR[c.limb], 4, cv2.LINE_AA)
            pulse[1] -= 1
        self.pulses = [p for p in self.pulses if p[1] > 0]

    def draw_toast(self, vis):
        if not self.toast:
            return
        msg, left = self.toast
        h, w = vis.shape[:2]
        s = h / 480
        (tw, th), _ = cv2.getTextSize(msg, FONT, 1.4 * s, 3)
        a = min(1.0, left / 8)
        col = tuple(int(c * a) for c in ACCENT)
        text(vis, msg, ((w - tw) // 2, int(h * 0.12) + th), 1.4 * s, col, max(2, int(2 * s)))
        self.toast[1] -= 1
        if self.toast[1] <= 0:
            self.toast = None

    # ----------------------------------------------------------- panels ---
    def stats(self, frame_idx=None):
        f0 = self.first_frame or 0
        f1 = self.last_frame if frame_idx is None else frame_idx
        t = max(0.0, ((f1 or 0) - f0) / self.fps) if self.first_frame is not None else 0.0
        m_per_px = None
        if self.torso_samples:
            m_per_px = (0.30 * self.args.climber_height) / float(np.median(self.torso_samples))
        height = path_len = None
        if self.center_path and m_per_px:
            ys = [p[2] for p in self.center_path]
            height = max(0.0, (ys[0] - min(ys)) * m_per_px)
            path_len = sum(math.dist(self.center_path[k - 1][1:], self.center_path[k][1:])
                           for k in range(1, len(self.center_path))) * m_per_px
        el = self.elbow_stats
        return {
            "climb_time_s": round(t, 1),
            "hand_moves": self.contacts.hand_moves,
            "foot_placements": self.contacts.foot_moves,
            "moves_per_min": round(self.contacts.hand_moves / (t / 60), 1) if t > 5 else None,
            "height_gained_m": round(height, 2) if height is not None else None,
            "body_path_m": round(path_len, 2) if path_len is not None else None,
            "straight_arm_pct": round(100 * sum(a >= STRAIGHT_ARM_DEG for a in el) / len(el), 1) if el else None,
            "avg_elbow_deg": round(float(np.mean(el)), 1) if el else None,
        }

    def side_panel(self, h, frame_idx, angles):
        W = int(h * 0.55)
        p = np.full((h, W, 3), PANEL_BG, np.uint8)
        s = h / 720
        st = self.stats(frame_idx)
        x0 = int(24 * s)

        text(p, "CLIMB VISION", (x0, int(48 * s)), 0.9 * s, ACCENT, 2, False)
        if (frame_idx // int(self.fps / 2)) % 2 == 0:
            cv2.circle(p, (W - int(70 * s), int(40 * s)), int(7 * s), (60, 60, 255), -1, cv2.LINE_AA)
        text(p, "REC", (W - int(56 * s), int(47 * s)), 0.55 * s, (200, 200, 200), 1, False)
        cv2.line(p, (x0, int(64 * s)), (W - x0, int(64 * s)), (70, 70, 70), 1)

        text(p, "TIME", (x0, int(100 * s)), 0.5 * s, (150, 150, 150), 1, False)
        text(p, fmt_time(st["climb_time_s"]), (x0, int(145 * s)), 1.4 * s, (255, 255, 255), 2, False)

        text(p, "MOVES", (x0, int(190 * s)), 0.5 * s, (150, 150, 150), 1, False)
        text(p, str(st["hand_moves"]), (x0, int(245 * s)), 2.0 * s, ACCENT, 3, False)
        text(p, "FEET", (x0 + int(W * 0.45), int(190 * s)), 0.5 * s, (150, 150, 150), 1, False)
        text(p, str(st["foot_placements"]), (x0 + int(W * 0.45), int(245 * s)), 2.0 * s, (90, 255, 130), 3, False)

        # elbow angle bars
        text(p, "ELBOW ANGLE", (x0, int(295 * s)), 0.5 * s, (150, 150, 150), 1, False)
        for k, side in enumerate(("L", "R")):
            y = int((315 + k * 34) * s)
            ang = angles.get(side)
            bw = W - 2 * x0 - int(70 * s)
            cv2.rectangle(p, (x0 + int(30 * s), y), (x0 + int(30 * s) + bw, y + int(18 * s)), (55, 55, 55), -1)
            if ang is not None:
                col = (90, 255, 130) if ang >= STRAIGHT_ARM_DEG else (40, 160, 255)
                cv2.rectangle(p, (x0 + int(30 * s), y), (x0 + int(30 * s) + int(bw * ang / 180), y + int(18 * s)), col, -1)
                text(p, f"{ang:.0f}", (x0 + int(38 * s) + bw, y + int(16 * s)), 0.5 * s, col, 1, False)
            text(p, side, (x0, y + int(16 * s)), 0.55 * s, SIDE_COLOR["left" if side == "L" else "right"], 1, False)
        mark = x0 + int(30 * s) + int(bw * STRAIGHT_ARM_DEG / 180)
        cv2.line(p, (mark, int(310 * s)), (mark, int(372 * s)), (200, 200, 200), 1)

        sa = st["straight_arm_pct"]
        text(p, "STRAIGHT ARMS", (x0, int(410 * s)), 0.5 * s, (150, 150, 150), 1, False)
        text(p, f"{sa:.0f}%" if sa is not None else "--", (x0, int(450 * s)), 1.1 * s, (90, 255, 130), 2, False)
        hg = st["height_gained_m"]
        text(p, "HEIGHT", (x0 + int(W * 0.45), int(410 * s)), 0.5 * s, (150, 150, 150), 1, False)
        text(p, f"{hg:.1f} m" if hg is not None else "--", (x0 + int(W * 0.45), int(450 * s)), 1.1 * s, (255, 255, 255), 2, False)

        # height profile sparkline (higher on the wall = higher on the graph)
        gy0, gy1 = int(490 * s), int(h - 30 * s)
        text(p, "HEIGHT PROFILE", (x0, gy0 - int(8 * s)), 0.5 * s, (150, 150, 150), 1, False)
        cv2.rectangle(p, (x0, gy0), (W - x0, gy1), (40, 40, 40), 1)
        prof = list(self.height_profile)
        if len(prof) > 2:
            lo, hi = min(prof), max(prof)
            rng = max(hi - lo, 1.0)
            n = self.height_profile.maxlen
            pts = [(x0 + int((W - 2 * x0) * k / n), gy0 + int((gy1 - gy0 - 8) * (v - lo) / rng) + 4)
                   for k, v in enumerate(prof)]
            cv2.polylines(p, [np.array(pts, np.int32)], False, ACCENT, 2, cv2.LINE_AA)
        return p

    def overlay_card(self, vis, frame_idx, angles):
        """Compact stats card drawn on the video (good for vertical Shorts/Reels)."""
        h, w = vis.shape[:2]
        s = w / 720
        st = self.stats(frame_idx)
        x1, y1, x2, y2 = int(20 * s), int(20 * s), int(330 * s), int(150 * s)
        roi = vis[y1:y2, x1:x2]
        vis[y1:y2, x1:x2] = cv2.addWeighted(roi, 0.35, np.full_like(roi, PANEL_BG), 0.65, 0)
        text(vis, fmt_time(st["climb_time_s"]), (x1 + int(14 * s), y1 + int(48 * s)), 1.2 * s, (255, 255, 255), 2, False)
        text(vis, f"MOVES {st['hand_moves']}", (x1 + int(14 * s), y1 + int(88 * s)), 0.8 * s, ACCENT, 2, False)
        sa = st["straight_arm_pct"]
        text(vis, f"STRAIGHT ARMS {sa:.0f}%" if sa is not None else "STRAIGHT ARMS --",
             (x1 + int(14 * s), y1 + int(118 * s)), 0.55 * s, (90, 255, 130), 1, False)

    # --------------------------------------------------------- beta map ---
    def beta_map(self, out_path):
        if not self.bg_samples:
            return
        # Median of frames over time removes the moving climber -> empty wall
        bg = np.median(np.stack(self.bg_samples), axis=0).astype(np.uint8)
        img = cv2.convertScaleAbs(bg, alpha=0.6)
        glow = np.zeros_like(img)
        h, w = img.shape[:2]
        th = max(2, int(h / 240))
        r = max(10, int(h / 55))

        if len(self.center_path) > 1:
            pts = self.center_path
            for k in range(1, len(pts)):
                col = turbo(k / len(pts))
                cv2.line(glow, pt(pts[k - 1][1:]), pt(pts[k][1:]), col, th * 4, cv2.LINE_AA)
                cv2.line(img, pt(pts[k - 1][1:]), pt(pts[k][1:]), col, th, cv2.LINE_AA)
        for c in self.contacts.contacts:
            p, col = pt((c.x, c.y)), LIMB_COLOR[c.limb]
            if c.limb.endswith("hand"):
                cv2.circle(glow, p, r, col, -1, cv2.LINE_AA)
                cv2.circle(img, p, r, col, 3, cv2.LINE_AA)
                text(img, str(c.move_number), (p[0] - r // 2, p[1] + r // 2), r / 20, (255, 255, 255), 2)
            else:
                cv2.rectangle(img, (p[0] - r + 4, p[1] - r + 4), (p[0] + r - 4, p[1] + r - 4), col, 3, cv2.LINE_AA)
        img = add_glow(img, glow, 0.9)

        # legend + stats card
        st = self.stats()
        s = h / 720
        lines = [f"Time {fmt_time(st['climb_time_s'])}", f"Moves {st['hand_moves']}   Feet {st['foot_placements']}"]
        if st["height_gained_m"] is not None:
            lines.append(f"Height {st['height_gained_m']:.1f} m (est.)")
        if st["straight_arm_pct"] is not None:
            lines.append(f"Straight arms {st['straight_arm_pct']:.0f}%")
        cw, ch = int(300 * s), int((60 + 34 * len(lines) + 40) * s)
        roi = img[int(16 * s):int(16 * s) + ch, int(16 * s):int(16 * s) + cw]
        roi[:] = cv2.addWeighted(roi, 0.3, np.full_like(roi, PANEL_BG), 0.7, 0)
        text(img, "BETA MAP", (int(30 * s), int(56 * s)), 0.9 * s, ACCENT, 2, False)
        for k, line in enumerate(lines):
            text(img, line, (int(30 * s), int((92 + 34 * k) * s)), 0.6 * s, (255, 255, 255), 1, False)
        ly = int((92 + 34 * len(lines)) * s)
        for k, limb in enumerate(LIMBS):
            x = int((30 + 68 * k) * s)
            cv2.circle(img, (x + int(6 * s), ly), int(6 * s), LIMB_COLOR[limb], -1, cv2.LINE_AA)
            text(img, LIMB_LABEL[limb], (x + int(16 * s), ly + int(6 * s)), 0.45 * s, (220, 220, 220), 1, False)
        cv2.imwrite(str(out_path), img)


# =========================================================================== #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="video file or webcam index")
    ap.add_argument("--weights", default="yolo11n-pose.pt", help="pose model: yolo11n/s/m-pose.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--layout", choices=["side", "overlay"], default="side",
                    help="side = stats panel next to video; overlay = card on top (vertical videos)")
    ap.add_argument("--max-height", type=int, default=1080, help="resize input so its height is at most this")
    ap.add_argument("--climber-height", type=float, default=1.75, help="metres, used for rough distance estimates")
    ap.add_argument("--dim", type=float, default=0.8, help="darken video (0-1) so the overlay stands out")
    ap.add_argument("--out", default="runs/climb")
    ap.add_argument("--show", action="store_true", help="show a live window (press q to quit)")
    args = ap.parse_args()

    model = YOLO(args.weights)
    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    analyzer = ClimbAnalyzer(fps, args)
    writer, frame_idx = None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.shape[0] > args.max_height:
            sc = args.max_height / frame.shape[0]
            frame = cv2.resize(frame, (int(frame.shape[1] * sc) // 2 * 2, args.max_height), interpolation=cv2.INTER_AREA)
        result = model.track(frame, persist=True, classes=[0], conf=args.conf, verbose=False)[0]
        vis = analyzer.process(frame, frame_idx, result)

        if writer is None:
            writer = cv2.VideoWriter(str(out_dir / "climb_overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps, (vis.shape[1], vis.shape[0]))
        writer.write(vis)
        if args.show:
            cv2.imshow("Climb Vision", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"\r  frame {frame_idx}" + (f"/{total}" if total else ""), end="", flush=True)

    cap.release()
    if writer:
        writer.release()
    if args.show:      # headless OpenCV builds have no window functions
        cv2.destroyAllWindows()

    analyzer.beta_map(out_dir / "beta_map.png")
    with open(out_dir / "contacts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "limb", "move_number", "x_px", "y_px"])
        for c in analyzer.contacts.contacts:
            w.writerow([round(c.time_s, 2), c.limb, c.move_number or "", round(c.x), round(c.y)])
    stats = analyzer.stats()
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))

    print("\n\n=== Climb summary ===")
    for k, v in stats.items():
        print(f"  {k:<18} {v}")
    print(f"\nSaved to {out_dir}/: climb_overlay.mp4, beta_map.png, contacts.csv, stats.json")


if __name__ == "__main__":
    main()
