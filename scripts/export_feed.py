"""Write the simulated feed to data/ as JSON (machine) and TXT (the brief's 'Frame 1: ...' format)."""
from drone_agent.config import ROOT, PropertyConfig
from drone_agent.simulator import feed_as_text, generate_feed, save_feed

if __name__ == "__main__":
    cfg = PropertyConfig.load()
    frames = generate_feed(cfg)
    save_feed(frames, ROOT / "data" / "simulated_feed.json")
    (ROOT / "data" / "simulated_feed.txt").write_text(feed_as_text(frames, cfg), encoding="utf-8")
    print(f"wrote {len(frames)} frames to data/simulated_feed.json and data/simulated_feed.txt")
