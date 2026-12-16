"""Offline perception for uploaded frames when no vision-AI key is configured.

Deliberately narrow: it only detects open flame, by colour. Fire is the one hazard that is
reliable to find this way at night (bright, saturated, orange-yellow, red > green > blue).
Tuned on the two real night clips in data/real_frames: the largest flame-coloured blob is
>= 0.31% of the frame on every fire keyframe and <= 0.16% on every parking-lot keyframe
(sodium street lights are small points), so the threshold sits at 0.25%.

People and vehicles need the vision model; this module says so instead of guessing.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .config import PropertyConfig
from .models import Detection
from .perception import make_detection

FIRE_BLOB_MIN_FRACTION = 0.0025


def flame_mask(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    b, g, r = (c.astype(np.int16) for c in cv2.split(img))
    mask = ((hsv[..., 0] <= 30) & (hsv[..., 1] >= 120) & (hsv[..., 2] >= 170)
            & (r > g) & (g > b) & (r - b > 90)).astype(np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def largest_flame_fraction(img: np.ndarray) -> float:
    n, _, stats, _ = cv2.connectedComponentsWithStats(flame_mask(img))
    biggest = max((int(s[cv2.CC_STAT_AREA]) for s in stats[1:n]), default=0)
    return biggest / float(img.shape[0] * img.shape[1])


class OfflineVision:
    """Same interface as LLMPerception.describe_image, so the upload flow can use either."""

    name = "offline colour scan (fire only)"

    def __init__(self, cfg: PropertyConfig):
        self.cfg = cfg

    def describe_image(self, image_path: str | Path, default_zone: str) -> tuple[str, list[Detection]]:
        img = cv2.imread(str(image_path))
        if img is None:
            return "Offline scan: frame could not be read.", []
        frac = largest_flame_fraction(img)
        zone = self.cfg.zone_name(default_zone)
        if frac >= FIRE_BLOB_MIN_FRACTION:
            det = make_detection("hazard", "fire", default_zone, confidence=min(0.95, 0.6 + frac * 40),
                                 attributes={"flame_area_pct": round(frac * 100, 2)})
            return (f"Offline scan: open flame detected at {zone}, covering about {frac * 100:.1f}% of the frame.",
                    [det])
        return f"Offline scan: no flame at {zone}. People and vehicles need the vision AI to be recognised.", []
