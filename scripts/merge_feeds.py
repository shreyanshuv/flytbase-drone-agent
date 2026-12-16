"""Join several processed clips into one night: sort every frame by time and renumber 1..N.

Each clip is processed on its own (its own zone, start time and frames folder), then merged:
  python -m scripts.merge_feeds data/clip_parking.json data/clip_fire.json --out data/real_feed.json
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from drone_agent.models import Frame
from drone_agent.simulator import load_feed, save_feed


def merge_feeds(feeds: list[list[Frame]]) -> list[Frame]:
    """Return one timeline: all frames in time order, frame_id renumbered from 1. Inputs are not changed."""
    ordered = sorted((f for feed in feeds for f in feed), key=lambda f: f.ts)
    return [replace(f, frame_id=n) for n, f in enumerate(ordered, start=1)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("feeds", nargs="+", help="feed JSON files written by video.process_video")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    missing = [p for p in args.feeds if not Path(p).exists()]
    if missing:
        raise SystemExit(f"Feed not found: {', '.join(missing)}")
    merged = merge_feeds([load_feed(p) for p in args.feeds])
    save_feed(merged, args.out)

    clips = []
    for p in args.feeds:
        meta_path = Path(p).with_suffix(".meta.json")
        clips.append(json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"feed": p})
    Path(args.out).with_suffix(".meta.json").write_text(json.dumps({"clips": clips}, indent=2), encoding="utf-8")
    print(f"merged {len(args.feeds)} clips -> {len(merged)} frames -> {args.out}")


if __name__ == "__main__":
    main()
