# Drone Security Analyst Agent

A prototype security agent for drones watching a property: a docked drone with a native integration, or an
older or third-party drone that only leaves a video file and a flight log. It runs a full agent loop on every frame:

**Perceive → Remember → Reason → Act → Explain**

0. **Ingest**: adapters bring any drone's data into one frame format: native telemetry, DJI `.SRT`, CSV flight logs, or video only. A missing field turns off only the rules that need it.
1. **Perceive**: a text-described or real frame becomes structured objects (rule parser or a vision LLM).
2. **Remember**: each object is matched to an entity seen earlier, with its visits, entries and dwell time.
3. **Reason**: deterministic rules raise alerts. A cumulative threat score builds per entity, with an evidence chain behind it.
4. **Act**: alerts become drone actions under an explicit autonomy policy. AUTO actions run immediately, NEEDS APPROVAL actions wait for a human, and flight safety overrides security.
5. **Explain**: alerts are fused into incidents with a story, and a Q&A agent answers questions over the index.

## Architecture

```mermaid
flowchart LR
    subgraph Input
      T[Telemetry<br/>zone, GPS, alt, battery, wind]
      V[Video frames<br/>text-simulated or real keyframes]
    end
    V --> KF[Keyframe sampler<br/>HSV-histogram scene change]
    KF --> P[Perception<br/>rule parser or VLM -> JSON]
    T --> P
    P --> M[Entity memory<br/>re-ID, visits, entries, dwell]
    M --> L[Event log]
    M --> R[Rules engine<br/>zone x time x dwell x history]
    T --> R
    R --> A[Alerts + recommendations]
    M --> TS[Threat scorer<br/>cumulative risk + evidence]
    A --> INC[Incident fusion<br/>alerts -> stories]
    TS --> INC
    A --> ACT[Action planner<br/>AUTO / APPROVAL / NOTIFY<br/>drone mode]
    P --> IDX[(SQLite index<br/>frames, detections, entities,<br/>alerts, logs + FTS5)]
    L --> IDX
    A --> IDX
    IDX --> QA[Q&A agent<br/>LLM tool-calling over the index]
    IDX --> UI[Streamlit dashboard]
    QA --> UI
```

**Core design decision: the LLM describes and explains; deterministic rules decide.**
Perception (rules or a VLM) turns a frame into structured facts. Entity memory adds history.
Alerts come from explicit rules over those facts, so they are auditable, testable, fast, and tunable
in `config/property.json` without touching prompts. The LLM is used where language is the job:
describing real frames, the one-line summary, and answering questions through query tools.

## Repository map

| Path | What it does |
|---|---|
| `drone_agent/perception.py` | Rule-based text parser + LLM/VLM perception, both normalised by `make_detection` |
| `drone_agent/memory.py` | Entity re-identification, episodes (separate visits), entries, dwell time |
| `drone_agent/rules.py` | 9 security rules (behaviour words and weapons read from `config/property.json`) + 4 telemetry safety rules, with de-duplication and cooldowns |
| `drone_agent/adapters.py` | Drone-agnostic ingestion: DJI .SRT and CSV flight-log parsers, GPS-to-zone, source capability profiles |
| `drone_agent/threat.py` | Cumulative per-entity risk score with evidence; fusing alerts into incidents |
| `drone_agent/actions.py` | Playbook of drone actions, autonomy policy, flight-safety override, drone mode |
| `drone_agent/mapview.py` | SVG property map: zones, drone and camera footprint, objects, alert pulses |
| `drone_agent/index.py` | SQLite + FTS5 frame index; query by object, kind, zone, time (crosses midnight) |
| `drone_agent/pipeline.py` | `SecurityAgent.ingest(frame)`: the per-frame agent loop |
| `drone_agent/qa.py` | Tool-calling Q&A agent, offline fallback router, one-sentence summary |
| `drone_agent/simulator.py` | Scripted 22-hour day (69 frames) + JSON feed IO |
| `video/process_video.py` | Real clip -> keyframes -> VLM -> feed JSON (run offline once) |
| `app.py` | Operator dashboard (9 pages): overview, live map, incidents + approvals, search, people & vehicles, activity, drone sources, drills, how it was built; floating Ask-the-agent |
| `docs/PROMPTS.md` | How I steered the AI assistant: what I asked for at each step, what I caught, and what I decided |
| `scripts/make_legacy_sample.py` | Generates the legacy-DJI demo source (synthetic .SRT + frame captions) |
| `tests/test_agent.py` | 39 behaviour tests |

## Run locally

```bash
pip install -r requirements.txt
python -m pytest -q                    # 39 tests
python -m streamlit run app.py
```

Optional LLM features (any OpenAI-compatible provider):

```bash
export LLM_API_KEY=...
export LLM_MODEL=gpt-4o-mini                 # or a Gemini / Groq model name
export LLM_BASE_URL=...                      # only for non-OpenAI providers' OpenAI-compatible endpoint
```

Without a key, the app runs fully on the deterministic path.

Open a specific source directly: `?source=native`, `?source=legacy`, or `?source=real`.

## Real video from any drone (optional)

```bash
python -m video.process_video --video DJI_0042.MP4 --srt DJI_0042.SRT    # older DJI drone + its flight file
python -m video.process_video --video clip.mp4 --telemetry-csv log.csv   # any drone with a CSV log
python -m video.process_video --video clip.mp4 --dry-run                 # check sampling first
python -m video.process_video --video clip.mp4 --zone main_gate \
    --start 2026-12-14T23:50:00 --time-scale 10 --sleep 4                # --time-scale stretches a short clip
```

This writes `data/real_feed.json` and `data/real_frames/`. Commit both and the dashboard shows a
second source, "Real clip". Review never triggers live VLM calls.

## Deploy (Streamlit Community Cloud)

1. Push this folder to a public GitHub repo.
2. On share.streamlit.io, create a new app with main file `app.py`.
3. Optional: add `LLM_API_KEY`, `LLM_MODEL` and `LLM_BASE_URL` under the app's Secrets.

## Known limitations

- Re-identification matches on attributes (color, make, model, clothing). Two identical white vans
  would merge. A production system needs appearance embeddings and plate OCR.
- The legacy-DJI demo uses a synthetic `.SRT` in the real bracketed format. The parser has been tested on samples of
  both DJI formats, not on a real drone's file.
- With video only, time-of-day comes from the operator-provided start time, and battery and geofence rules are off.
- "Today" means the feed's window; there is no multi-day retention policy yet.
