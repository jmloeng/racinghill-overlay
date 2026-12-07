"""Ghost-run OVERLAY renderer (Racinghill). Production version of scripts/overlay-test (feasibility test 2026-10-25).

Run A is the main video; run B's skier is cut out and drawn over A as a see-through "ghost" with a thin cyan outline.
With OVERLAY_SAM=1 (GPU worker, ghost_sam.py): the "solid" ghost owner + William chose 2026-11-08 — SAM 2 cut-out incl.
skis at 90 %, soft dark shadow, no outline.
One pass over both videos, constant memory:
  1. Align every frame: SIFT on the background (skier masked out with the AI ZOOM track, videos.track), RANSAC
     homography B -> A. Frame-to-frame optical flow inside each video predicts the next alignment; the direct match pulls
     it back 35 % per frame (no jitter). A failed/odd direct match is bridged by the prediction for up to 2 s.
  2. Cut out B's racer: YOLO11-seg (ONNX) in a 640x640 crop around the track position / the racer's last position.
  3. Compose: warped racer at 70 % + cyan outline + labels + timer; an arrow at the edge when the ghost is off-screen.
  4. ffmpeg: H.264, yuv420p, faststart.

Timing: frame i of the output = A at startA + i/fps, B at startA + offsetS + i/fps (one fixed offset, like GhostLine).

Local test without login (writes the MP4 locally):
  python overlay.py a.mp4 b.mp4 out.mp4 --offset 0.68 --start 5 --track-a ta.json --track-b tb.json --name-a "William" --name-b "Maxi"
"""
import os
import sys
import time
import json
import queue
import threading
import subprocess
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from seg import Segmenter, crop_at, letterbox, SIZE
import ghost_sam

WORK = 960              # feature work resolution (longest side)
MAX_SECONDS = 40        # longest overlay
OUT_MAX_W = 1920        # output never larger than 1080p
GHOST_ALPHA = 0.7
SOLID_ALPHA = 0.9       # "solid" ghost (SAM 2): 90 %, no shadow (owner 2026-11-27), no outline
CYAN = (255, 230, 0)    # BGR
BLUE_LINE = (255, 130, 0)  # BGR, the ghost (outline, label, race line) when race lines are on
RED_LINE = (29, 0, 232)    # BGR, video 1's race line
ALPHA_FUSE = 0.35       # how hard a direct match pulls the predicted alignment
HERE = os.path.dirname(os.path.abspath(__file__))
FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",            # container (fonts-dejavu-core)
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",               # macOS (local test)
    "C:/Windows/Fonts/arialbd.ttf",
]


class OverlayError(Exception):
    """Error with a message that can be shown to the user as is."""


# ───────────────────────── helpers (from scripts/overlay-test/common.py) ─────────────────────────

def track_pos(track, t):
    """skier centre (x, y as 0..1) at time t from an AI ZOOM track, or None"""
    pts = (track or {}).get("pts") if isinstance(track, dict) else None
    if not pts:
        return None
    if t < pts[0][0] - 0.5 or t > pts[-1][0] + 0.5:
        return None
    ts = [p[0] for p in pts]
    return float(np.interp(t, ts, [p[1] for p in pts])), float(np.interp(t, ts, [p[2] for p in pts]))


def track_from(an, t0, step_s, old=None):
    """A track like AI ZOOM's ({"pts": [[t, x, y], ...]}, x / y as 0..1) from the race-line analysis: whom it followed.
    2026-11-29 (Herman vs Magnus): the AI ZOOM track can sit on a bystander for a whole clip; the analysis picks the
    racer by who moves over the snow, so when it found the racer in most frames its path is used for everything
    that asks "where is the racer" (the ghost's cut-out, hiding the racer from the line-up). Else the old track."""
    W, H = an.get("size") or (0, 0)
    boxes = an.get("boxes") or []
    if not W or not H or an.get("found", 0) < 0.5 * max(1, len(boxes)):
        return old
    pts = [[round(t0 + k * step_s, 3), round((b[0] + b[2]) / 2 / W, 4), round((b[1] + b[3]) / 2 / H, 4)]
           for k, b in enumerate(boxes) if b is not None and k % 3 == 0]
    return {"pts": pts, "from": "analysis"} if len(pts) >= 5 else old


_clahe_local = threading.local()


def prep_gray(frame, scale):
    small = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    c = getattr(_clahe_local, "c", None)
    if c is None:
        c = _clahe_local.c = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    return c.apply(g)


def skier_mask(shape, pos=None, box=None, bw=0.13, bh=0.26):
    """255 = background usable for matching. Hides the skier (track position or a segmentation box) and the borders."""
    h, w = shape[:2]
    m = np.full((h, w), 255, np.uint8)
    if pos is not None:
        x, y = pos
        x0, x1 = int((x - bw / 2) * w), int((x + bw / 2) * w)
        y0, y1 = int((y - bh / 2) * h), int((y + bh / 2) * h)
        m[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 0
    if box is not None:
        x0, y0, x1, y1 = [int(v) for v in box]
        m[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = 0
    m[:6, :] = 0
    m[-6:, :] = 0
    m[:, :6] = 0
    m[:, -6:] = 0
    return m


_sift_local = threading.local()


def sift_feats(gray, mask):
    s = getattr(_sift_local, "s", None)
    if s is None:
        s = _sift_local.s = cv2.SIFT_create(nfeatures=2500, contrastThreshold=0.015)
    return s.detectAndCompute(gray, mask)


def good_pairs(fb, fa, ratio=0.78):
    """ratio-test matches between two feature sets: (B points, A points) or None"""
    kb, db = fb
    ka, da = fa
    if db is None or da is None or len(kb) < 10 or len(ka) < 10:
        return None
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(db, da, k=2)
    good = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < ratio * n.distance]
    if len(good) < 8:
        return None
    return np.float32([kb[m.queryIdx].pt for m in good]), np.float32([ka[m.trainIdx].pt for m in good])


def match_h(fb, fa, ratio=0.78, thr=3.0, pairs=None):
    """homography mapping B points -> A points (work res). returns H, inliers"""
    pairs = pairs or good_pairs(fb, fa, ratio)
    if pairs is None or len(pairs[0]) < 12:
        return None, 0
    pb, pa = pairs
    H, inl = cv2.findHomography(pb, pa, cv2.USAC_MAGSAC, thr, maxIters=5000, confidence=0.999)
    if H is None:
        return None, 0
    return H, int(inl.sum())


SIM_MIN = 12          # inliers for the simple model (a chance fit of 12 matches to 4 numbers is practically impossible)


def match_sim(pairs, thr=4.0):
    """Fallback when too little matches for a homography (flat light, tight zoom, only gates and a lift tower in
    view): shift + zoom + small roll only (4 numbers instead of 8), so far fewer matches are enough.
    returns H (3x3), inliers"""
    if pairs is None or len(pairs[0]) < SIM_MIN:
        return None, 0
    M, inl = cv2.estimateAffinePartial2D(pairs[0], pairs[1], method=cv2.RANSAC, ransacReprojThreshold=thr,
                                         maxIters=5000, confidence=0.999)
    if M is None:
        return None, 0
    zoom = float(np.hypot(M[0, 0], M[1, 0]))
    roll = abs(float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))))
    if not (0.35 < zoom < 2.9) or roll > 10:
        return None, 0
    return np.vstack([M, [0, 0, 1]]).astype(np.float64), int(inl.sum())


def match_any(fb, fa, wb, hb, wa, ha, need_h=30):
    """Best way to lay B over A: homography when enough matches, else the simple model.
    returns H, inliers, kind ("h" / "sim" / None)"""
    pairs = good_pairs(fb, fa)
    H, n = match_h(fb, fa, pairs=pairs)
    if H is not None and n >= need_h and h_sane(H, wb, hb, wa, ha):
        return H, n, "h"
    H, n = match_sim(pairs)
    if H is not None and n >= SIM_MIN and h_sane(H, wb, hb, wa, ha):
        return H, n, "sim"
    return None, 0, None


def corners(w, h):
    return np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)


def h_sane(H, wb, hb, wa, ha):
    """reject degenerate homographies: sensible scale, mild perspective, convex corner quad"""
    if H is None or not np.isfinite(H).all():
        return False
    d = cv2.perspectiveTransform(corners(wb, hb), H).reshape(-1, 2).astype(np.float32)
    s = cv2.contourArea(d) / (wa * ha)
    if not (0.1 < s < 9):
        return False
    if not cv2.isContourConvex(d):
        return False
    if abs(H[2, 0]) * wb > 0.6 or abs(H[2, 1]) * hb > 0.6:
        return False
    return True


def corners_dev(H1, H2, w, h):
    c = np.float32([[0, 0], [w, 0], [w, h], [0, h], [w / 2, h / 2]]).reshape(-1, 1, 2)
    a = cv2.perspectiveTransform(c, H1).reshape(-1, 2)
    b = cv2.perspectiveTransform(c, H2).reshape(-1, 2)
    return float(np.max(np.linalg.norm(a - b, axis=1)))


def blend_h(Hp, Hd, alpha, w, h):
    """move predicted homography towards the direct one (corner interpolation)"""
    c = corners(w, h)
    a = cv2.perspectiveTransform(c, Hp).reshape(-1, 2)
    b = cv2.perspectiveTransform(c, Hd).reshape(-1, 2)
    m = (1 - alpha) * a + alpha * b
    return cv2.getPerspectiveTransform(c.reshape(-1, 2), m.astype(np.float32))


def flow_h(g0, g1, mask0):
    """frame-to-frame homography (g0 -> g1) with sparse LK optical flow"""
    p0 = cv2.goodFeaturesToTrack(g0, 800, 0.005, 8, mask=mask0)
    if p0 is None or len(p0) < 15:
        return None
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(21, 21), maxLevel=4)
    ok = st.reshape(-1) == 1
    if ok.sum() < 15:
        return None
    H, _ = cv2.findHomography(p0[ok], p1[ok], cv2.USAC_MAGSAC, 2.0)
    return H


def scale_mat(s):
    return np.diag([s, s, 1.0])


def translate(dx, dy):
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], np.float64)


# ───────────────────────── video input ─────────────────────────

class Reader:
    """Sequential frame reader that hands out the frame nearest to a requested time (forward only)."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise OverlayError("Could not open the video file.")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        if not (1 <= self.fps <= 240):
            self.fps = 25.0
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.idx = -1
        self.frame = None
        self.ended = False

    @property
    def duration(self):
        return self.n / self.fps if self.n else 0

    def at(self, t):
        """(frame, index, is_new) nearest to time t, or (None, idx, False) after the end / before 0"""
        if t < -0.5 / self.fps:
            return None, -1, False
        k = max(0, int(round(t * self.fps)))
        new = False
        while self.idx < k:
            if self.ended:
                return None, self.idx, False
            if self.idx < k - 1:
                ok, f = self.cap.grab(), None      # skipped frame: no need to decode into an image
            else:
                ok, f = self.cap.read()
            if not ok:
                self.ended = True
                return None, self.idx, False
            self.idx += 1
            if self.idx == k:
                self.frame, new = f, True
        return self.frame, self.idx, new


# ───────────────────────── labels ─────────────────────────

def load_font(px):
    for p in FONT_PATHS:
        if os.path.exists(p):
            return ImageFont.truetype(p, px)
    return ImageFont.load_default()


def label_image(text, px, color_rgb):
    """RGBA label (text on a dark translucent box), rendered once with Pillow (handles æøå, ä …)."""
    font = load_font(px)
    tmp = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    x0, y0, x1, y1 = tmp.textbbox((0, 0), text, font=font)
    pad = int(px * 0.45)
    im = Image.new("RGBA", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), (0, 0, 0, 140))
    ImageDraw.Draw(im).text((pad - x0, pad - y0), text, font=font, fill=color_rgb + (255,))
    a = np.array(im)
    bgr = a[..., [2, 1, 0]].astype(np.float32)
    alpha = a[..., 3:4].astype(np.float32) / 255.0
    return bgr, alpha


def paste(frame, lab, x, y):
    bgr, alpha = lab
    h, w = bgr.shape[:2]
    H, W = frame.shape[:2]
    if x >= W or y >= H:
        return
    w2, h2 = min(w, W - x), min(h, H - y)
    roi = frame[y:y + h2, x:x + w2].astype(np.float32)
    a = alpha[:h2, :w2]
    frame[y:y + h2, x:x + w2] = (roi * (1 - a) + bgr[:h2, :w2] * a).astype(np.uint8)


def edge_arrow(frame, cx, cy, scale):
    """cyan arrow at the frame edge pointing to an off-screen ghost"""
    H, W = frame.shape[:2]
    m = int(40 * scale)
    px, py = float(np.clip(cx, m, W - m)), float(np.clip(cy, m, H - m))
    d = np.array([cx - px, cy - py])
    n = np.linalg.norm(d)
    if n < 1:
        return
    d /= n
    p = np.array([px, py])
    s = 26 * scale
    tip = p + d * s
    left = p - d * s * 0.6 + np.array([-d[1], d[0]]) * s * 0.8
    right = p - d * s * 0.6 - np.array([-d[1], d[0]]) * s * 0.8
    pts = np.int32([tip, left, right])
    ov = frame.copy()
    cv2.fillConvexPoly(ov, pts, CYAN, cv2.LINE_AA)
    cv2.addWeighted(ov, 0.8, frame, 0.2, 0, frame)


def _disc(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def solid_ghost(roi, g, m, oH):
    """the "solid" ghost (2026-11-08 style test): cut-out at 90 %, no coloured outline. The soft shadow round it was
    dropped on 2026-11-27 (owner: not needed — the coloured dot over the head says who is who).
    roi: output pixels (changed in place), g: warped ghost pixels, m: warped mask 0..255 (same size)."""
    a3 = cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), 0.8)[..., None] * SOLID_ALPHA
    roi[:] = np.clip(roi.astype(np.float32) * (1 - a3) + g.astype(np.float32) * a3, 0, 255).astype(np.uint8)


def head_top(mask, x0, y0):
    """top of a person mask: (x, y) in the mask's frame (x0, y0 = where the mask sits). x = middle of the top 15 %
    (the head, not a raised pole tip at the side)."""
    ys, xs = np.nonzero(mask > 128)
    if len(xs) < 20:
        return None
    top, h = ys.min(), ys.max() - ys.min() + 1
    band = ys <= top + max(2, 0.15 * h)
    return float(np.median(xs[band])) + x0, float(top) + y0


def standing(speed, k, fps):
    """race-line analysis says the person it follows stands still at frame k (moved < 0.5 body heights/s over the
    last 0.5 s): a coach or a bystander, not a racer. Unknown → False."""
    if speed is None or k >= len(speed):
        return False
    win = [v for v in speed[max(0, k - int(0.5 * fps)):k + 1] if v is not None]
    return len(win) >= 3 and max(win) < 0.5


def mv_still(an, k, lim=0.12):
    """the race-line analysis' own still check at frame k: the one it follows moved < lim body heights over ~0.4 s
    compared with everyone it saw then (raceline.analyse "mv"; standing coaches 0.00–0.05, racers mostly > 0.2)"""
    mv = an.get("mv") if an is not None else None
    return mv is not None and k < len(mv) and mv[k] is not None and mv[k] < lim


class StillCheck:
    """does the person drawn (ghost / dot) move over the snow? Its feet now vs up to 0.5 s ago, carried by the camera
    motion of the race-line analysis (Hs). Racers move >= 1 body height/s; standing coaches ~0. Measures the person
    actually drawn, not the one the race-line analysis follows (beta 2026-11-27: those differed for a moment).
    Only measures one and the same person (2026-11-27, Christian vs Karl Johan 7-10 s): when the box jumps to someone
    else (more than a body height in one frame, or a much bigger / smaller box) the measuring starts again, so a
    coach is not called "moving" just because the racer was there 0.5 s ago. verdict(): "move", "still", "new"
    (person picked < 0.2 s ago, not measured yet) or "na" (no camera motion, e.g. without race lines)."""

    def __init__(self, Hs, fps, size=None):
        self.Hs, self.fps, self.seen = Hs, fps, {}     # k -> (foot, height, frame this person was first seen)
        self.size = size                               # (w, h) of the frames: a box cut by the edge has no real feet

    def verdict(self, k, box):
        from raceline import apply, chain
        if self.Hs is None or box is None:
            return "na"
        foot, h = ((box[0] + box[2]) / 2, box[3]), max(10.0, box[3] - box[1])
        start = k
        j = next((j for j in (k - 1, k - 2, k - 3) if j in self.seen), None)
        if j is not None:
            pf, ph, ps = self.seen[j]
            p = apply(chain(self.Hs, j, k), pf)
            if np.hypot(foot[0] - p[0], foot[1] - p[1]) < h * (k - j) and 0.67 < h / ph < 1.5:
                start = ps                                 # same person as a moment ago
        self.seen[k] = (foot, h, start)
        if self.size is not None and (box[0] <= 2 or box[2] >= self.size[0] - 2 or box[3] >= self.size[1] - 2):
            return "new"                                   # cut by the edge of the picture: feet unknown
        span = min(k - start, max(1, int(0.5 * self.fps)))
        if span < max(1, int(0.3 * self.fps)):
            return "new"
        j = next((j for j in range(k - span, k) if j in self.seen and self.seen[j][2] == start), None)
        if j is None:
            return "new"
        p = apply(chain(self.Hs, j, k), self.seen[j][0])
        d = np.hypot(foot[0] - p[0], foot[1] - p[1]) / h      # body heights moved over the snow
        # moving = >= 0.5 body heights/s AND >= 0.25 body heights in all (camera motion is a few px off in a fast pan)
        return "move" if d * self.fps / (k - j) >= 0.5 and d >= 0.25 else "still"


class HeadDot:
    """small coloured dot over a racer's head (owner 2026-11-27: same red / blue as the names), glides instead of
    jumping, goes as soon as the racer is lost (a dot held 0.3 s hung in the air while the camera panned, beta 2026-11-27)."""

    def __init__(self, color, oW, oH):
        self.color, self.r = color, max(5, round(min(oW, oH) / 110))
        self.p, self.miss = None, 99

    def update(self, p, fps):
        if p is None:
            self.miss += 1
            if self.miss > 1:
                self.p = None
            return
        if self.p is None or self.miss > 1 or np.hypot(p[0] - self.p[0], p[1] - self.p[1]) > 12 * self.r:
            self.p = p
        else:
            self.p = (0.55 * self.p[0] + 0.45 * p[0], 0.55 * self.p[1] + 0.45 * p[1])
        self.miss = 0

    def draw(self, frame):
        if self.p is None:
            return
        r = self.r
        c = (int(round(self.p[0] * 16)), int(round((self.p[1] - 1.6 * r) * 16)))   # 4 fractional bits: smooth glide
        cv2.circle(frame, c, (r + max(1, r // 4)) * 16, (25, 25, 25), -1, cv2.LINE_AA, 4)
        cv2.circle(frame, c, r * 16, self.color, -1, cv2.LINE_AA, 4)


# ───────────────────────── same spot? ─────────────────────────

# Also hits same-spot runs with too little background to match (fog, flat light, a tight zoom following the racer:
# Hintertux 04.11, Morten/Birk + Karoline/William), so the message names those causes too.
SAME_SPOT_ERROR = ("These two runs can't be lined up: too little of the background matches between them. "
                   "That happens when they were filmed from different spots, in fog or flat light, or zoomed in "
                   "tight on the racer. Wider shots with terrain, lifts or trees in view work best.")


NO_RACER_ERROR = ("The two videos line up, but the racer in video 2 was hardly found: too small in the picture or "
                  "hidden most of the time. Runs where the racer is bigger in the picture work best.")


def spans_of(flags, dt, min_len=0.4, join=0.4):
    """[True/False per sample] -> [[from_s, to_s], ...]: short holes closed, short blips dropped"""
    out, start = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            a, b = start * dt, i * dt
            if out and a - out[-1][1] <= join:
                out[-1][1] = b
            else:
                out.append([a, b])
            start = None
    return [[round(a, 1), round(b, 1)] for a, b in out if b - a >= min_len]


def lineup_scan(a_path, b_path, start_a, start_b, seconds, every=0.5, most=40):
    """Do the two videos line up? One frame pair every half second over the whole overlay (same matching as the
    render). returns (dt, [kind or None per sample])"""
    RA, RB = Reader(a_path), Reader(b_path)
    span = seconds
    if RA.duration:
        span = min(span, RA.duration - start_a)
    if RB.duration:
        span = min(span, RB.duration - start_b)
    span = max(0.0, span - 0.3)
    dt = max(every, span / most)
    kinds = []
    for x in np.arange(0, span + 1e-6, dt):
        fa, _, _ = RA.at(start_a + x)
        fb, _, _ = RB.at(start_b + x)
        if fa is None or fb is None:
            break
        ga, gb = prep_gray(fa, WORK / max(fa.shape[:2])), prep_gray(fb, WORK / max(fb.shape[:2]))
        _, _, kind = match_any(sift_feats(gb, skier_mask(gb.shape)), sift_feats(ga, skier_mask(ga.shape)),
                               gb.shape[1], gb.shape[0], ga.shape[1], ga.shape[0], need_h=25)
        kinds.append(kind)
    return dt, kinds


SPOT_MIN_S = 1.5        # seconds of the overlay that must line up in the quick check


def check_same_spot(a_path, b_path, start_a, start_b, seconds, log=print):
    """Quick check before the real work: which parts of the overlay line up? Runs filmed from different spots
    (e.g. Cam Pos 1 vs Cam Pos 2) match almost nowhere. Until 2026-11 this took 6 samples and wanted 2 of them,
    which threw out pairs that line up for a third of the run (Aurdal SL 27.11: gates + a lift tower on snow, two
    zoom levels). Raises OverlayError; returns (good, samples, [[from_s, to_s], ...],
    seconds looked at)."""
    dt, kinds = lineup_scan(a_path, b_path, start_a, start_b, seconds)
    n, good = len(kinds), sum(1 for k in kinds if k)
    spans = spans_of([bool(k) for k in kinds], dt, min_len=0)
    log(f"same spot check: {good}/{n} frame pairs match ({sum(1 for k in kinds if k == 'sim')} simple), lines up {spans}")
    if n >= 3 and good * dt < SPOT_MIN_S:
        raise OverlayError(SAME_SPOT_ERROR)
    return good, n, spans, n * dt


# ───────────────────────── the renderer ─────────────────────────

def render(a_path, b_path, out_path, *, offset_s, start_a, track_a=None, track_b=None, name_a="", name_b="",
           model_path=None, max_seconds=MAX_SECONDS, progress=None, threads=None, log=print, lines=False):
    """lines: also draw both racers' race lines (raceline.py) — video 1 red, the ghost blue. Analysis first (both videos
    at once), then the usual render with the lines drawn under the ghost."""
    T0 = time.time()
    model_path = model_path or os.environ.get("OVERLAY_MODEL") or os.path.join(HERE, "model", "yolo11s-seg.onnx")
    ncpu = threads or int(os.environ.get("OVERLAY_THREADS") or 0) or os.cpu_count() or 4  # Cloud Run: set to the vCPUs
    if os.environ.get("OVERLAY_CV_THREADS"):
        cv2.setNumThreads(int(os.environ["OVERLAY_CV_THREADS"]))
    seg = Segmenter(model_path, threads=int(os.environ.get("OVERLAY_ORT_THREADS") or max(1, ncpu // 2)))
    RA, RB = Reader(a_path), Reader(b_path)
    fps_in = RA.fps
    step = 2 if fps_in > 32 else 1                  # 50/60 fps sources → 25/30 fps output (half the work)
    fps = fps_in / step
    start_a = max(0.0, float(start_a))
    start_b = start_a + float(offset_s)
    if RA.duration and start_a >= RA.duration - 0.5:
        raise OverlayError("The start point is at the very end of video 1.")
    if RB.duration and (start_b < -0.2 or start_b >= RB.duration - 0.5):
        raise OverlayError("The moment you picked in video 2 is outside that video.")
    total = int(min(max_seconds, (RA.duration - start_a) if RA.duration else max_seconds) * fps)
    total = max(1, total)
    _, _, scan_spans, scan_s = check_same_spot(a_path, b_path, start_a, start_b, total / fps, log=log)
    # only the part that lines up: nothing after the last stretch that matches (+2 s) is worth rendering - the ghost
    # would be gone for the rest. The start is kept (the clock starts where the user put it).
    solid_spans = [sp for sp in scan_spans if sp[1] - sp[0] >= 1.0] or scan_spans
    cut_s = None
    # (scan_s: the check stops where video 2 ends - that is not a cut, the render stops there by itself)
    if solid_spans and solid_spans[-1][1] + 2.0 < scan_s - 2.0 and (solid_spans[-1][1] + 2.0) * fps < total:
        cut_s = round(total / fps - (solid_spans[-1][1] + 2.0), 1)
        total = int((solid_spans[-1][1] + 2.0) * fps)
        log(f"lines up until {solid_spans[-1][1]} s: overlay cut to {total / fps:.1f} s")
    p_render = (lambda p: progress(p)) if progress else None
    lineA = lineB = an_a = an_b = None
    if lines:
        from raceline import analyse, line_for, Delta
        parts = [0.0, 0.0]

        def prog(n):
            def f(p):
                parts[n] = p
                if progress:
                    progress(0.5 * (parts[0] + parts[1]) / 2)
            return f
        with ThreadPoolExecutor(max_workers=2) as ex:
            fa_ = ex.submit(analyse, a_path, start_a, step / fps_in, total, seg, track_a, prog(0), log)
            fb_ = ex.submit(analyse, b_path, start_b, step / fps_in, total, seg, track_b, prog(1), log)
            an_a, an_b = fa_.result(), fb_.result()
        track_a = track_from(an_a, start_a, step / fps_in, track_a)
        track_b = track_from(an_b, start_b, step / fps_in, track_b)
        lineA, lineB = line_for(an_a), line_for(an_b)
        lineA.plain = lineB.plain = True
        delta = Delta(an_a, an_b, fps)
        log(f"race lines: racer found A {an_a['found']}/{total}, B {an_b['found']}/{total}, tail A {lineA.tail} B {lineB.tail}, analysis {time.time() - T0:.0f}s")
        if progress:
            p_render = lambda p: progress(0.5 + 0.5 * p)  # noqa: E731

    # frame sizes / scales
    fa0, _, _ = RA.at(start_a)
    fb0, _, _ = RB.at(max(0.0, start_b))
    if fa0 is None or fb0 is None:
        raise OverlayError("Could not read the videos at the chosen moment.")
    hA, wA = fa0.shape[:2]
    hB, wB = fb0.shape[:2]
    sA, sB = WORK / max(wA, hA), WORK / max(wB, hB)          # full → work
    waW, haW, wbW, hbW = round(wA * sA), round(hA * sA), round(wB * sB), round(hB * sB)
    so = min(1.0, OUT_MAX_W / max(wA, hA) if wA >= hA else 1080 / wA)  # A full → output (max 1080p)
    oW, oH = int(round(wA * so)) // 2 * 2, int(round(hA * so)) // 2 * 2
    to_out_from_Awork = scale_mat(so / sA)
    from_Bfull_to_Bwork = scale_mat(sB)
    ui = oH / 1080.0 if oW >= oH else oW / 1080.0

    ghost_col = BLUE_LINE if lines else CYAN       # with race lines the ghost and its line are blue, video 1 red
    col_a = RED_LINE if lines else (255, 255, 255)   # BGR, same as video 1's name
    lab_a = label_image((name_a or "Video 1").upper(), int(44 * ui), tuple(int(c) for c in col_a[::-1]))
    dot_a, dot_b = HeadDot(col_a, oW, oH), HeadDot(ghost_col, oW, oH)
    lab_b = label_image(f"{(name_b or 'Video 2').upper()} (ghost)", int(44 * ui), tuple(int(c) for c in ghost_col[::-1]))
    th_line = max(3, round(oW / 380))
    lab_y2 = int(40 * ui) + lab_a[0].shape[0] + int(12 * ui)

    ff = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{oW}x{oH}", "-r", f"{fps:.6f}",
         "-i", "-", "-c:v", "libx264", "-preset", os.environ.get("OVERLAY_X264_PRESET", "veryfast"), "-crf", "22",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path],
        stdin=subprocess.PIPE)

    # Decoding in its own thread (prefetch) so it overlaps with the analysis
    q = queue.Queue(maxsize=6)

    def reader():
        try:
            for k in range(total):
                ta = start_a + k * step / fps_in
                fa, ia, _ = RA.at(ta)
                if fa is None:
                    break
                fb, ib, newb = RB.at(start_b + k * step / fps_in)
                q.put((k, ta, fa, fb, ib, newb or k == 0))  # k 0: frame already read for the sizes
        except Exception as e:  # noqa: BLE001
            q.put(e)
        q.put(None)

    threading.Thread(target=reader, daemon=True).start()

    pool = ThreadPoolExecutor(max_workers=5)
    st = {"direct": 0, "predicted": 0, "lost": 0, "no_b": 0, "ghost": 0, "frames": 0, "sim": 0}
    lined = []                    # per output frame: is the ghost's video laid over video 1?
    cand_prev = None              # last frame's direct match (a first lock on few matches wants two that agree)
    prevA = prevB = None          # (gray, mask)
    H = None                      # B work → A work
    since_direct = 999
    seg_prev = None               # last racer centre in B (full px)
    seg_age = 99
    b_end_frames = 0
    last_progress = 0
    MB_I = np.eye(3)
    seg_res_prev = None
    last_box_B = None             # racer box in B (full px), hides the racer from matching when there is no track
    featsB = None
    status = ""
    gap, gap_labs = None, {}      # race lines on: time gap at the same spot (raceline.Delta), labels by text

    def segment(fb, tb):
        """racer mask in B: (mask crop, x0, y0, box_full) or None"""
        tp = track_pos(track_b, tb)
        exp = None
        analysed = isinstance(track_b, dict) and track_b.get("from") == "analysis"
        if analysed:
            # the race-line analysis says where the racer is in every frame: take the person THERE, not whoever was
            # taken last (which kept a bystander once it had one - Herman vs Magnus 2026-11-29) and nobody when the
            # analysis has no racer at this moment
            if tp is None:
                return None
            exp, lim = (tp[0] * wB, tp[1] * hB), 120
        elif seg_prev is not None and seg_age <= 3:
            exp, lim = seg_prev, 120
        elif tp is not None:
            exp, lim = (tp[0] * wB, tp[1] * hB), 260
        if exp is None:
            # no track and no recent racer: look at the whole frame, take the most confident person
            img, s = letterbox(fb)
            res = seg.persons(img, conf=0.3)
            if not res:
                return None
            bx = max(res, key=lambda r: r[1])[0] / s
            exp, lim = ((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2), 400
        crop, x0, y0 = crop_at(fb, exp[0], exp[1])
        best = None
        for box, conf, m in seg.persons(crop):
            bx = box + np.array([x0, y0, x0, y0], np.float32)
            cx, cy = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2
            dist = float(np.hypot(cx - exp[0], cy - exp[1]))
            score = dist - 40 * conf
            if best is None or score < best[0]:
                best = (score, m, bx, dist, conf)
        if best is None or best[3] >= lim:
            return None
        _, m, bx, _, cf = best
        hgt = bx[3] - bx[1]
        r_ = max(3, int(hgt * 0.06))
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1, 2 * r_ + 1)))
        m = cv2.GaussianBlur(m, (0, 0), max(1.5, r_ / 2))
        return m, x0, y0, bx, float(cf)

    a_prev = [None, 99]           # racer A's last centre (full px), frames since
    still_a = StillCheck(an_a["Hs"] if an_a is not None else None, fps, (wA, hA))
    still_b = StillCheck(an_b["Hs"] if an_b is not None else None, fps, (wB, hB))

    def find_a(fa, k, ta):
        """racer A's head (full A px) for the dot: YOLO round the race-line box / AI ZOOM track / last seen"""
        exp, lim = None, 0
        if an_a is not None and an_a["boxes"][k] is not None:
            bx = an_a["boxes"][k]
            exp, lim = ((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2), 0.6 * (bx[3] - bx[1]) + 30
        elif a_prev[0] is not None and a_prev[1] <= 3:
            exp, lim = a_prev[0], 120
        else:
            tp = track_pos(track_a, ta)
            if tp is not None:
                exp, lim = (tp[0] * wA, tp[1] * hA), 260
        if exp is None:
            return None
        crop, x0, y0 = crop_at(fa, exp[0], exp[1])
        best = None
        for box, conf, m in seg.persons(crop):
            bx = box + np.array([x0, y0, x0, y0], np.float32)
            d = float(np.hypot((bx[0] + bx[2]) / 2 - exp[0], (bx[1] + bx[3]) / 2 - exp[1]))
            if d < lim and (best is None or d - 40 * conf < best[0]):
                best = (d - 40 * conf, m, bx)
        if best is None:
            a_prev[1] += 1
            return None
        _, m, bx = best
        a_prev[0], a_prev[1] = ((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2), 0
        if still_a.verdict(k, bx) in ("still", "new") or mv_still(an_a, k) or (lineA is not None and standing(lineA.speed, k, fps)):
            # someone standing still (racer hidden behind a knoll, beta 2026-11-27 Christian vs Karl Johan 11–13 s:
            # both dots sat on a coach), or someone just picked who hasn't been seen moving yet — no dot rather
            # than the wrong person
            return None
        return head_top(m, x0, y0)

    # ── SAM 2 ghost: YOLO over every B frame first (also the fallback), then SAM 2 follows the racer ──
    sam_res, sam_stats = None, {}
    solid = ghost_sam.enabled()
    if solid:
        try:
            T1 = time.time()
            RB2 = Reader(b_path)
            store = ghost_sam.FrameStore(wB, hB)
            yolo_res = {}
            for k in range(total):
                fb, ib, newb = RB2.at(start_b + k * step / fps_in)
                if fb is None:
                    if ib >= 0 and RB2.ended:
                        break
                    continue
                if ib in yolo_res:
                    continue
                r = segment(fb, ib / RB2.fps)
                yolo_res[ib] = r
                store.add(ib, fb)
                if r is not None:
                    bx = r[3]
                    seg_prev, seg_age = ((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2), 0
                else:
                    seg_age += 1
                if progress and k % 20 == 0:
                    progress(0.1 * k / total if not lines else 0.5 + 0.05 * k / total)
            RB2.cap.release()
            seg_prev, seg_age = None, 99
            log(f"sam: YOLO pre-pass {len(yolo_res)} B frames, {sum(v is not None for v in yolo_res.values())} with the racer, {time.time() - T1:.1f}s")
            fpsB = RB.fps

            def ref(j):
                tp = track_pos(track_b, j / fpsB)
                return None if tp is None else (tp[0] * wB, tp[1] * hB)
            sam_res, sam_stats = ghost_sam.ghost_masks(store, yolo_res, wB, hB, log=log, ref=ref)
            sam_stats["sam_total_s"] = round(time.time() - T1, 1)
            del store
        except Exception as e:  # noqa: BLE001  never fail the overlay because of SAM: YOLO ghost (solid look)
            log(f"sam: failed, YOLO ghost instead: {type(e).__name__}: {e}")
            sam_res, sam_stats = None, {"sam_error": f"{type(e).__name__}: {e}"[:200]}
            seg_prev, seg_age = None, 99
        if progress:
            base = 0.5 if lines else 0.0
            p_render = lambda p: progress(base + 0.1 + (0.9 - base) * p if not lines else 0.6 + 0.4 * p)  # noqa: E731

    try:
        while True:
            item = q.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            k, ta, fa, fb, ib, newb = item
            tb = ib / RB.fps if fb is not None else None
            if fb is None:
                b_end_frames += 1
                if b_end_frames > 2 * fps:      # ghost's video ended 2 s ago: stop
                    break

            # ── parallel per-frame work ──
            ga = pool.submit(prep_gray, fa, sA)
            ha = pool.submit(find_a, fa, k, ta)
            gb = pool.submit(prep_gray, fb, sB) if (fb is not None and newb) else None
            if sam_res is not None:
                sg = None
                seg_res_sam = sam_res.get(ib) if fb is not None else None
            else:
                sg = pool.submit(segment, fb, tb) if (fb is not None and newb) else None
            ga = ga.result()
            posA = track_pos(track_a, ta)
            maskA = skier_mask(ga.shape, posA)
            fA = pool.submit(sift_feats, ga, maskA)
            flA = pool.submit(flow_h, prevA[0], ga, prevA[1]) if (prevA is not None and an_a is None) else None
            if gb is not None:
                gbv = gb.result()
                posB = track_pos(track_b, tb)
                # no track: hide the racer's last box instead
                boxB = last_box_B * sB if (posB is None and last_box_B is not None) else None
                maskB = skier_mask(gbv.shape, posB, boxB)
                fB = pool.submit(sift_feats, gbv, maskB)
                flB = pool.submit(flow_h, prevB[0], gbv, prevB[1]) if (prevB is not None and an_a is None) else None
            if sam_res is not None:
                seg_res = seg_res_sam
            else:
                seg_res = sg.result() if sg is not None else (seg_res_prev if fb is not None else None)

            # ── alignment (sequential fusion, as in align.py) ──
            MA = flA.result() if flA is not None else None
            if MA is not None and not h_sane(MA, waW, haW, waW, haW):
                MA = None
            if fb is None:
                H = None
                st["no_b"] += 1
                status = "no_b"
            else:
                if gb is not None:
                    MB = flB.result() if flB is not None else None
                    if MB is not None and not h_sane(MB, wbW, hbW, wbW, hbW):
                        MB = None
                    featsB = fB.result()
                else:
                    MB = MB_I                    # same B frame as last time (B has a lower frame rate)
                if an_a is not None and k > 0:
                    # race lines on: the race-line analysis has steadier camera motion (keyframe SIFT, no drift)
                    MA = scale_mat(sA) @ an_a["Hs"][k] @ scale_mat(1 / sA)
                    MB = scale_mat(sB) @ an_b["Hs"][k] @ scale_mat(1 / sB)
                pred = None
                if H is not None and MA is not None and MB is not None and prevA is not None:
                    pred = MA @ H @ np.linalg.inv(MB)
                    pred /= pred[2, 2]
                Hd, n, kind = (match_any(featsB, fA.result(), wbW, hbW, waW, haW) if featsB is not None
                               else (None, 0, None))
                ok = kind is not None
                if ok and pred is not None:
                    # a match far from where the camera motion says it should be: wrong unless we've drifted long
                    if corners_dev(pred, Hd, wbW, hbW) > 60 and since_direct < (25 if kind == "h" else 2 * fps):
                        ok = False
                elif ok and kind == "sim" and n < 20:
                    # first lock on few matches (gates look alike): the frame before must say the same
                    if cand_prev is None or corners_dev(cand_prev, Hd, wbW, hbW) > 80:
                        ok = False
                cand_prev = Hd if kind is not None else None
                if ok:
                    H = Hd if pred is None else blend_h(pred, Hd, ALPHA_FUSE if kind == "h" else 0.2, wbW, hbW)
                    since_direct = 0
                    status = "direct"
                    st["sim"] += kind == "sim"
                elif pred is not None and since_direct < (4 if an_a is not None else 2) * fps:
                    H = pred
                    since_direct += 1
                    status = "predicted"
                else:
                    H = None
                    since_direct += 1
                    status = "lost"
                st[status] += 1
            lined.append(H is not None)
            prevA = (ga, maskA)
            if gb is not None:
                prevB = (gbv, maskB)

            # racer tracking state
            if sam_res is not None and seg_res is not None:
                last_box_B = seg_res[3]
            if sg is not None:
                if seg_res is not None:
                    bx = seg_res[3]
                    seg_prev = ((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2)
                    seg_age = 0
                    last_box_B = bx
                else:
                    seg_age += 1
            seg_res_prev = seg_res

            # ── compose ──
            frame = cv2.resize(fa, (oW, oH), interpolation=cv2.INTER_AREA) if (oW, oH) != (wA, hA) else fa.copy()
            if lineA is not None:          # race lines under the ghost: the ghost's (mapped into A) first, A's on top
                lineA.step(k)
                lineB.step(k)
                if H is not None:
                    lineB.draw(frame, BLUE_LINE, th_line, to_out_from_Awork @ H @ from_Bfull_to_Bwork)
                lineA.draw(frame, RED_LINE, th_line, scale_mat(so))
                gap = delta.step(k, scale_mat(so),
                                 (to_out_from_Awork @ H @ from_Bfull_to_Bwork) if H is not None else None, oH,
                                 sure=status == "direct")
                if k % max(1, int(fps / 2)) == 0:   # gap over time, for checking a wrong gap afterwards (stats)
                    st.setdefault("gap_trace", []).append([round(k / fps, 1), None if gap is None else round(gap, 2), status[:1]])
            ghost_head = None
            vb = still_b.verdict(k, seg_res[3]) if (seg_res is not None and fb is not None) else "na"
            on_b = seg_res is not None and an_b is not None and an_b["boxes"][k] is not None and ghost_sam.iou(seg_res[3], an_b["boxes"][k]) > 0.2
            if seg_res is not None and fb is not None and (vb == "still" or (on_b and mv_still(an_b, k, 0.08)) or (
                    lineB is not None and an_b["boxes"][k] is not None and standing(lineB.speed, k, fps)
                    and ghost_sam.iou(seg_res[3], an_b["boxes"][k]) > 0.2)):
                seg_res = None            # the ghost would be someone standing still (a coach), not the racer
                st["ghost_still"] = st.get("ghost_still", 0) + 1
            if H is not None and seg_res is not None:
                m, x0, y0, bx = seg_res[:4]
                Hf = to_out_from_Awork @ H @ from_Bfull_to_Bwork            # B full px → output px
                ys, xs = np.nonzero(m > 8)
                if len(xs):
                    bx0, by0 = int(xs.min()) + x0, int(ys.min()) + y0
                    bx1, by1 = min(wB, int(xs.max()) + x0 + 1), min(hB, int(ys.max()) + y0 + 1)
                    c = np.float32([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]]).reshape(-1, 1, 2)
                    d = cv2.perspectiveTransform(c, Hf).reshape(-1, 2)
                    dx0, dy0 = np.floor(d.min(0)).astype(int)
                    dx1, dy1 = np.ceil(d.max(0)).astype(int)
                    cx, cy = d.mean(0)
                    pad = 2
                    ex0, ey0, ex1, ey1 = max(0, dx0 - pad), max(0, dy0 - pad), min(oW, dx1 + pad), min(oH, dy1 + pad)
                    if ex1 - ex0 > 2 and ey1 - ey0 > 2 and (dx1 - dx0) < 3 * oW:
                        # warp only the racer's region: B crop → output ROI
                        Hroi = translate(-ex0, -ey0) @ Hf @ translate(bx0, by0)
                        srcB = fb[by0:by1, bx0:bx1]
                        srcM = np.ascontiguousarray(m[by0 - y0:by1 - y0, bx0 - x0:bx1 - x0])
                        size = (ex1 - ex0, ey1 - ey0)
                        wB_ = cv2.warpPerspective(srcB, Hroi, size, flags=cv2.INTER_LINEAR)
                        wM = cv2.warpPerspective(srcM, Hroi, size, flags=cv2.INTER_LINEAR)
                        roi = frame[ey0:ey1, ex0:ex1]
                        if solid:
                            solid_ghost(roi, wB_, wM, oH)
                            st["ghost"] += 1
                            cnts = None
                            ghost_head = head_top(wM, ex0, ey0)
                        else:
                            a = wM.astype(np.float32)[..., None] / 255.0 * GHOST_ALPHA
                            roi[:] = (roi * (1 - a) + wB_ * a).astype(np.uint8)
                            cnts, _ = cv2.findContours((wM > 100).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        if not solid:
                            ghost_head = head_top(wM, ex0, ey0)
                        if cnts:
                            ov = roi.copy()
                            cv2.drawContours(ov, cnts, -1, ghost_col, max(2, int(2 * ui)), cv2.LINE_AA)
                            cv2.addWeighted(ov, 0.6, roi, 0.4, 0, roi)
                            st["ghost"] += 1
                    elif not (0 <= cx < oW and 0 <= cy < oH) and abs(cx) < 4 * oW and abs(cy) < 4 * oH:
                        edge_arrow(frame, cx, cy, ui)
            pa = ha.result()
            dot_a.update(None if pa is None else (pa[0] * so, pa[1] * so), fps)
            # dot only once the ghost is seen moving
            dot_b.update(ghost_head if (vb != "new" and not (on_b and mv_still(an_b, k))) else None, fps)
            dot_b.draw(frame)
            dot_a.draw(frame)
            paste(frame, lab_a, int(40 * ui), int(40 * ui))
            paste(frame, lab_b, int(40 * ui), lab_y2)
            if gap is not None:
                # TV-style gap box under the clock: video 1 vs the ghost at the same spot, green = video 1 ahead
                txt = f"{'+' if gap >= 0.005 else '−' if gap <= -0.005 else '±'}{abs(gap):.2f}"
                if txt not in gap_labs:
                    gap_labs[txt] = label_image(txt, int(54 * ui), (232, 0, 29) if gap >= 0.005 else (0, 200, 90) if gap <= -0.005 else (255, 255, 255))
                lab = gap_labs[txt]
                paste(frame, lab, oW - lab[0].shape[1] - int(40 * ui), int(100 * ui))
                st["gap"] = round(gap, 2)
            t_rel = k / fps
            cv2.putText(frame, f"{t_rel:5.2f}s", (oW - int(200 * ui), int(80 * ui)), cv2.FONT_HERSHEY_DUPLEX, 1.1 * ui,
                        (0, 0, 0), max(3, int(5 * ui)), cv2.LINE_AA)
            cv2.putText(frame, f"{t_rel:5.2f}s", (oW - int(200 * ui), int(80 * ui)), cv2.FONT_HERSHEY_DUPLEX, 1.1 * ui,
                        (255, 255, 255), max(1, int(2 * ui)), cv2.LINE_AA)
            try:
                ff.stdin.write(frame.tobytes())
            except BrokenPipeError:
                raise OverlayError("The video encoder stopped.")
            st["frames"] += 1
            if p_render and time.time() - last_progress > 2:
                last_progress = time.time()
                p_render(k / total)
            if k % 100 == 0:
                log(f"frame {k}/{total} {status} {time.time() - T0:.1f}s")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        try:
            ff.stdin.close()
        except Exception:  # noqa: BLE001
            pass
        ff.wait()
    if ff.returncode != 0:
        raise OverlayError("The video encoder failed.")
    n = max(1, st["frames"])
    with_b = max(1, n - st["no_b"])
    stats = {
        "frames": st["frames"], "fps": round(fps, 2), "seconds": round(st["frames"] / fps, 1),
        "aligned_pct": round(100 * st["direct"] / with_b, 1), "bridged": st["predicted"], "lost": st["lost"],
        "ghost_pct": round(100 * st["ghost"] / with_b, 1), "render_s": round(time.time() - T0, 1),
        "size": [oW, oH], "cpus": ncpu,
        # which seconds of the overlay the ghost is laid over video 1 (the app tells the user when it isn't all)
        "lineup": spans_of(lined, 1 / fps), "lineup_s": round(sum(lined) / fps, 1), "simple": st["sim"],
        "both_s": round(with_b / fps, 1),          # seconds where video 2 had a picture at all
    }
    if cut_s:
        stats["cut_s"] = cut_s
    if solid:
        stats.update(ghost="solid", **sam_stats)
    if lineA is not None:
        stats.update(lines=True, line_a_pct=round(100 * lineA.drawn / n, 1), line_b_pct=round(100 * lineB.drawn / n, 1),
                     tail=[lineA.tail, lineB.tail], gap_s=st.get("gap"), gap_trace=st.get("gap_trace", []), ghost_still=st.get("ghost_still", 0),
                     racer_switch=[an_a.get("switches", 0), an_b.get("switches", 0)])
    if st["frames"] < fps:
        raise OverlayError("The overlay would be shorter than one second.")
    if sum(lined) < SPOT_MIN_S * fps:
        raise OverlayError(SAME_SPOT_ERROR)
    # lines up, but hardly any ghost to show (racer tiny and far away, hidden, or taken for someone standing): say
    # so instead of handing over video 1 with nothing on it. Finished production overlays have had >= 40 % ghost.
    if st["ghost"] < 0.25 * sum(lined) and st["ghost"] < 3 * fps:
        raise OverlayError(NO_RACER_ERROR)
    return stats


# ───────────────────────── local test ─────────────────────────

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("out")
    ap.add_argument("--offset", type=float, required=True)
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--track-a")
    ap.add_argument("--track-b")
    ap.add_argument("--name-a", default="Video 1")
    ap.add_argument("--name-b", default="Video 2")
    ap.add_argument("--model")
    ap.add_argument("--seconds", type=float, default=MAX_SECONDS)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--lines", action="store_true", help="also draw both race lines")
    a = ap.parse_args()
    load = lambda p: json.load(open(p, encoding="utf-8")) if p else None  # noqa: E731
    stats = render(a.a, a.b, a.out, offset_s=a.offset, start_a=a.start, track_a=load(a.track_a), track_b=load(a.track_b),
                   name_a=a.name_a, name_b=a.name_b, model_path=a.model, max_seconds=a.seconds, threads=a.threads,
                   progress=lambda p: print(f"progress {p * 100:.0f}%", flush=True), lines=a.lines)
    print("RESULT", json.dumps(stats))
