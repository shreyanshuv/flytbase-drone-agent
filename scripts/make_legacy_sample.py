"""Create the 'legacy DJI drone' demo source.

Writes two files that mimic what an older DJI drone leaves on its SD card after a manual
night patrol flown by a guard:
  data/samples/legacy_dji_patrol.SRT          per-second flight subtitles (GPS, rel_alt, time) - no battery
  data/samples/legacy_dji_patrol_frames.json  frame captions at key moments (stand-in for VLM output on the MP4)
The SRT is synthetic (bracketed DJI format); swap in a real SRT + VLM captions for a real flight.
"""
import json
from datetime import datetime, timedelta

from drone_agent.config import ROOT, PropertyConfig

START = datetime(2026, 12, 14, 22, 5, 0)
WAYPOINTS = [(0, "main_gate"), (100, "driveway"), (200, "garage"), (330, "backyard"), (1000, "backyard"),
             (1050, "perimeter_north"), (1120, "perimeter_north"), (1180, "main_gate")]
OBSERVATIONS = [
    (0, "Main gate closed, no activity"),
    (110, "Grey Hyundai Creta parked on driveway"),
    (210, "Garage side door open; ladder leaning against garage wall"),
    (360, "Man in dark jacket crouching near backyard wall"),
    (480, "Man in dark jacket crouching near backyard wall"),
    (600, "Man in dark jacket standing near backyard wall, looking at house windows"),
    (780, "Man in dark jacket standing near backyard wall"),
    (990, "Man in dark jacket standing near backyard wall"),
    (1060, "Man in dark jacket walking toward north perimeter"),
    (1110, "Man in dark jacket climbing north perimeter wall"),
    (1180, "Main gate clear, no activity"),
]


def position(cfg, t):
    for (t0, z0), (t1, z1) in zip(WAYPOINTS, WAYPOINTS[1:]):
        if t0 <= t <= t1:
            a, b = cfg.zones[z0], cfg.zones[z1]
            f = 0 if t1 == t0 else (t - t0) / (t1 - t0)
            return a["lat"] + (b["lat"] - a["lat"]) * f, a["lon"] + (b["lon"] - a["lon"]) * f
    z = cfg.zones[WAYPOINTS[-1][1]]
    return z["lat"], z["lon"]


def main():
    cfg = PropertyConfig.load()
    out = ROOT / "data" / "samples"
    out.mkdir(parents=True, exist_ok=True)
    blocks = []
    for i, t in enumerate(range(0, 1200, 2), start=1):
        lat, lon = position(cfg, t)
        alt = 64.0 if 590 <= t <= 640 else 30.0      # pilot briefly climbs above the 60 m ceiling
        ts = START + timedelta(seconds=t)
        h, m, s = t // 3600, (t % 3600) // 60, t % 60
        blocks.append(
            f"{i}\n{h:02d}:{m:02d}:{s:02d},000 --> {h:02d}:{m:02d}:{s + 1:02d},000\n"
            f"<font size=\"28\">FrameCnt: {i * 60}, DiffTime: 33ms\n{ts:%Y-%m-%d %H:%M:%S}.000\n"
            f"[iso: 3200] [shutter: 1/60.0] [fnum: 2.8] [ev: 0] [focal_len: 24.00] "
            f"[latitude: {lat:.6f}] [longitude: {lon:.6f}] [rel_alt: {alt:.3f} abs_alt: {alt + 560:.3f}] </font>\n")
    (out / "legacy_dji_patrol.SRT").write_text("\n".join(blocks), encoding="utf-8")
    (out / "legacy_dji_patrol_frames.json").write_text(
        json.dumps([{"t": t, "description": d} for t, d in OBSERVATIONS], indent=2), encoding="utf-8")
    print(f"wrote {len(blocks)} SRT blocks and {len(OBSERVATIONS)} frame captions to {out}")


if __name__ == "__main__":
    main()
