"""Real-video path for ANY drone: sample frames -> keep scene changes -> VLM perception -> feed JSON.

Works with a docked drone's recording, an older/third-party drone's SD-card MP4, or an RTSP URL.
Telemetry is optional: pass the DJI .SRT file (--srt) or a CSV flight log (--telemetry-csv) if the
drone wrote one; otherwise the agent runs video-only and skips the rules that need telemetry.

Run offline once; the dashboard replays the saved feed, so the deployed app never needs
live VLM calls (no rate-limit failures during review).

Example:
  python -m video.process_video --video clips/gate.mp4 --zone main_gate \
      --start 2026-12-14T23:50:00 --time-scale 10 --out data/real_feed.json
  python -m video.process_video --video DJI_0042.MP4 --srt DJI_0042.SRT     # legacy DJI drone
  python -m video.process_video --video clip.mp4 --telemetry-csv flight.csv  # any drone with a CSV log
  python -m video.process_video --video clips/gate.mp4 --dry-run    # test sampling without an API key
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2

from drone_agent.adapters import frames_from_observations, parse_dji_srt, parse_flight_csv
from drone_agent.config import ROOT, PropertyConfig
from drone_agent.llm import get_client, vision_model
from drone_agent.perception import LLMPerception
from drone_agent.simulator import save_feed


def sample_keyframes(video: str, out_dir: Path, every_s: float = 1.0, threshold: float = 0.30,
                     max_gap_s: float = 10.0, width: int = 640) -> tuple[list[tuple[float, Path, float]], int]:
    """Sample one frame every `every_s` seconds; keep it only if the scene changed.

    Change = Bhattacharyya distance between HSV histograms of this frame and the last KEPT
    frame. A keyframe is also forced every `max_gap_s` so slow changes (someone standing
    still) are still re-checked.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(fps * every_s)))
    kept, sampled, idx = [], 0, 0
    prev_hist, last_kept_t = None, float("-inf")
    while cap.grab():
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            sampled += 1
            t = idx / fps
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            change = 1.0 if prev_hist is None else float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
            if change >= threshold or t - last_kept_t >= max_gap_s:
                path = out_dir / f"frame_{len(kept) + 1:04d}.jpg"
                cv2.imwrite(str(path), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
                kept.append((t, path, change))
                prev_hist, last_kept_t = hist, t
        idx += 1
    cap.release()
    return kept, sampled


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default=str(ROOT / "data" / "real_feed.json"))
    ap.add_argument("--frames-dir", default=str(ROOT / "data" / "real_frames"))
    ap.add_argument("--zone", default="main_gate", help="zone the drone camera is pointed at")
    ap.add_argument("--start", default="2026-12-14T23:50:00", help="wall-clock time of the first frame")
    ap.add_argument("--time-scale", type=float, default=1.0,
                    help="seconds of simulated wall-clock per second of video (stretch a short clip)")
    ap.add_argument("--every", type=float, default=1.0)
    ap.add_argument("--threshold", type=float, default=0.30)
    ap.add_argument("--max-gap", type=float, default=10.0)
    ap.add_argument("--sleep", type=float, default=0.0, help="pause between VLM calls (free-tier rate limits)")
    ap.add_argument("--dry-run", action="store_true", help="sample frames only; no VLM calls")
    ap.add_argument("--max-frames", type=int, default=0, help="process only the first N keyframes (cheap test)")
    ap.add_argument("--srt", help="DJI .SRT flight subtitle file recorded with the video")
    ap.add_argument("--telemetry-csv", help="CSV flight log (time, latitude, longitude, altitude, battery...)")
    args = ap.parse_args()

    cfg = PropertyConfig.load()
    if args.dry_run and args.out == str(ROOT / "data" / "real_feed.json"):
        args.out = str(ROOT / "data" / "dry_run_feed.json")   # never let a dry run replace the real feed
    kept, sampled = sample_keyframes(args.video, Path(args.frames_dir), args.every, args.threshold, args.max_gap)
    print(f"sampled {sampled} frames, kept {len(kept)} keyframes "
          f"({100 * (1 - len(kept) / max(sampled, 1)):.0f}% fewer VLM calls)")

    perception = None
    if not args.dry_run:
        client = get_client()
        if client is None:
            raise SystemExit("Set LLM_API_KEY (and LLM_BASE_URL / LLM_VISION_MODEL if not OpenAI), or use --dry-run")
        perception = LLMPerception(cfg, client, vision_model())

    if args.max_frames:
        kept = kept[:args.max_frames]
    track = None
    if args.srt:
        track = parse_dji_srt(Path(args.srt).read_text(encoding="utf-8", errors="ignore"))
    elif args.telemetry_csv:
        track = parse_flight_csv(Path(args.telemetry_csv).read_text(encoding="utf-8", errors="ignore"))
    if track is not None:
        print(f"telemetry: {len(track)} samples from {track.source}; capabilities {track.capabilities()}")
        if args.time_scale != 1.0:
            print("note: --time-scale is ignored for timestamps that come from the drone's own telemetry")

    start = datetime.fromisoformat(args.start)
    observations = []
    for n, (t, path, change) in enumerate(kept, start=1):
        if perception:
            description, dets = perception.describe_image(path, args.zone)
            if args.sleep:
                time.sleep(args.sleep)
        else:
            description, dets = f"Keyframe at {t:.1f}s (dry run, scene change {change:.2f})", []
        abs_path = Path(path).resolve()
        # POSIX slashes so the saved path also resolves on Linux (Streamlit Cloud).
        rel = abs_path.relative_to(ROOT).as_posix() if abs_path.is_relative_to(ROOT) else abs_path.as_posix()
        observations.append({"t": t * (args.time_scale if track is None else 1.0), "description": description,
                             "image_path": rel, "detections": dets})
        print(f"[{n}/{len(kept)}] t={t:.1f}s {description}")

    source = "legacy_dji" if args.srt else ("csv_log" if args.telemetry_csv else "video_only")
    frames = frames_from_observations(observations, cfg, track=track, start=start, source=source,
                                      default_zone=args.zone)
    save_feed(frames, args.out)
    meta = {"video": Path(args.video).name, "sampled": sampled, "kept": len(kept), "every_s": args.every,
            "threshold": args.threshold, "time_scale": args.time_scale, "zone": args.zone, "source": source,
            "telemetry": track.capabilities() if track else None}
    Path(args.out).with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
