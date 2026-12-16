"""Offline perception for uploaded clips when no vision-AI key is configured.

Deliberately narrow, and honest about it:
  * Fire: flame-coloured pixels (orange-yellow, red > green > blue) covering >= 0.65% of the frame,
    and only in a dark scene. In daylight, brick, signs and traffic lights look the same, so the
    scan does not guess there.
  * Moving figure: two frames 0.25 s apart, the camera's own motion cancelled with an ORB + RANSAC
    homography, then frame difference. A tall moving blob (>= 1.5% of the frame, taller than wide)
    is reported as an UNIDENTIFIED figure. Telling a person from an animal needs the vision AI.

Tuned on four clips at 640 px width: a night fire (flame 0.71-1.92%), a lit gate at night with an
intruder (lamp 0.17-0.55%, figure found in 8 of 20 moments), a night parking lot from a moving drone
(flame <= 0.42%, no figure) and a daytime street (skipped for fire: too bright).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .config import PropertyConfig
from .models import Detection
from .perception import make_detection

SCAN_WIDTH = 640
FIRE_MIN_FRACTION = 0.0065     # flame-coloured share of the frame
DARK_MAX_MEAN = 70             # mean grey level (0-255); above this the colour test is unreliable
PAIR_DT_S = 0.25               # gap between the two frames compared for motion
MOTION_DIFF = 25               # grey-level change that counts as motion
MOVER_MIN_FRACTION = 0.015     # moving blob must cover this share of the frame
MOVER_MIN_ASPECT = 1.2         # height / width: people standing or walking are taller than wide
SHAKE_MAX_FRACTION = 0.20      # more motion than this = the alignment failed, ignore the moment


def _resize(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(img, (SCAN_WIDTH, int(SCAN_WIDTH * h / w))) if w != SCAN_WIDTH else img


def flame_mask(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    b, g, r = (c.astype(np.int16) for c in cv2.split(img))
    mask = ((hsv[..., 0] <= 30) & (hsv[..., 1] >= 120) & (hsv[..., 2] >= 170)
            & (r > g) & (g > b) & (r - b > 90)).astype(np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def fire_score(img: np.ndarray) -> tuple[float, float]:
    """(flame share of the frame, mean brightness), measured at SCAN_WIDTH."""
    small = _resize(img)
    return float(flame_mask(small).mean()), float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean())


def is_fire(img: np.ndarray) -> tuple[bool, float]:
    frac, brightness = fire_score(img)
    return frac >= FIRE_MIN_FRACTION and brightness <= DARK_MAX_MEAN, frac


def _read_at(cap: cv2.VideoCapture, t: float) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
    ok, frame = cap.read()
    return _resize(frame) if ok else None


def _align(prev: np.ndarray, cur: np.ndarray) -> np.ndarray:
    """Warp prev onto cur so a drifting drone camera does not look like motion everywhere."""
    g1, g2 = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (prev, cur))
    orb = cv2.ORB_create(1500)
    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 20 or len(k2) < 20:
        return prev
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    if len(matches) < 20:
        return prev
    p1 = np.float32([k1[m.queryIdx].pt for m in matches])
    p2 = np.float32([k2[m.trainIdx].pt for m in matches])
    hom, _ = cv2.findHomography(p1, p2, cv2.RANSAC, 3.0)
    return prev if hom is None else cv2.warpPerspective(prev, hom, (cur.shape[1], cur.shape[0]))


def moving_figure(prev: np.ndarray, cur: np.ndarray) -> float:
    """Share of the frame covered by the largest tall moving blob; 0.0 when there is none."""
    warped = _align(prev, cur)
    a, b = (cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (5, 5), 0) for x in (warped, cur))
    valid = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) > 0
    motion = ((cv2.absdiff(a, b) > MOTION_DIFF) & valid).astype(np.uint8)
    motion = cv2.dilate(cv2.morphologyEx(motion, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), np.ones((7, 7), np.uint8))
    motion &= 1 - cv2.dilate(flame_mask(cur), np.ones((9, 9), np.uint8))  # flickering flames are not figures
    area = float(cur.shape[0] * cur.shape[1])
    if motion.sum() / area > SHAKE_MAX_FRACTION:
        return 0.0
    n, _, stats, _ = cv2.connectedComponentsWithStats(motion)
    best = 0.0
    for s in stats[1:n]:
        frac = s[cv2.CC_STAT_AREA] / area
        if frac >= MOVER_MIN_FRACTION and s[cv2.CC_STAT_HEIGHT] >= MOVER_MIN_ASPECT * s[cv2.CC_STAT_WIDTH]:
            best = max(best, frac)
    return best


def clip_is_dark(video_path: str | Path, samples: int = 5) -> bool:
    """Mean brightness of a few frames across the clip; used to guess day or night when no clock is given."""
    cap = cv2.VideoCapture(str(video_path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    levels = []
    for k in range(samples):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n * k // samples))
        ok, frame = cap.read()
        if ok:
            levels.append(float(cv2.cvtColor(_resize(frame), cv2.COLOR_BGR2GRAY).mean()))
    cap.release()
    return bool(levels) and sum(levels) / len(levels) <= DARK_MAX_MEAN


class OfflineVision:
    """Same describe_image interface as LLMPerception, plus describe_moment for clips (adds motion)."""

    name = "offline scan (fire at night, moving figures)"

    def __init__(self, cfg: PropertyConfig):
        self.cfg = cfg

    def _describe(self, fire: tuple[bool, float], figure: float, zone_id: str) -> tuple[str, list[Detection]]:
        zone = self.cfg.zone_name(zone_id)
        found, frac = fire
        dets, parts = [], []
        if found:
            dets.append(make_detection("hazard", "fire", zone_id, confidence=min(0.95, 0.6 + frac * 20),
                                       attributes={"flame_area_pct": round(frac * 100, 2), "source": "offline colour"}))
            parts.append(f"open flame covering about {frac * 100:.1f}% of the frame")
        if figure:
            dets.append(make_detection("person", None, zone_id, noun="Unidentified figure", action="moving",
                                       confidence=0.5, attributes={"source": "offline motion"}))
            parts.append("an unidentified figure moving (the vision AI is needed to say who or what it is)")
        if parts:
            return f"Offline scan at {zone}: " + "; ".join(parts) + ".", dets
        return f"Offline scan: no flame and no moving figure at {zone}.", []

    def describe_image(self, image_path: str | Path, default_zone: str) -> tuple[str, list[Detection]]:
        img = cv2.imread(str(image_path))
        if img is None:
            return "Offline scan: frame could not be read.", []
        return self._describe(is_fire(img), 0.0, default_zone)

    def describe_moment(self, video_path: str | Path, t: float, default_zone: str) -> tuple[str, list[Detection]]:
        cap = cv2.VideoCapture(str(video_path))
        try:
            cur = _read_at(cap, t)
            prev = _read_at(cap, t - PAIR_DT_S if t >= PAIR_DT_S else t + PAIR_DT_S)
        finally:
            cap.release()
        if cur is None:
            return "Offline scan: frame could not be read.", []
        figure = moving_figure(prev, cur) if prev is not None else 0.0
        return self._describe(is_fire(cur), figure, default_zone)
