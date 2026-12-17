### How I worked with AI

I built this with **Claude** (Anthropic): first in a claude.ai chat, then in **Claude Code** on my laptop.
The AI wrote most of the code. **I set the direction**: what to build, in what order, what was not good enough,
and what to fix. My messages were short and informal, so each step below sums up what I asked for in plain words,
why I asked, and what came out of it.

---

#### 1 · Set the scope before writing code
**What I asked for:** I shared the job description, my resume and the brief, and asked for a plan built around what
is actually graded: the deployed link, the report and the video.

**Why:** the code is not reviewed, so time spent on things nobody sees is wasted.

**Result:** a plan, and the design I chose to defend: **the AI describes, fixed rules decide.** The brief's example
("a blue F150 entered **twice**") showed me the agent needs memory across frames, not just detection per frame.

#### 2 · Build the core loop first
**What I asked for:** the full agent loop end to end before any UI polish: frames in, then perception, memory,
rules and alerts.

**Result:** a simulated 22-hour day (69 snapshots with telemetry), entity memory (visits, entries, dwell time),
security and drone-safety rules with de-duplication, a searchable frame index, a Q&A agent and 26 tests.

#### 3 · Check it on my own machine
**What I did:** ran it on my Windows laptop instead of trusting the AI's output. When `streamlit` was not on my
PATH, I sent back the terminal error. We switched to `python -m streamlit run app.py`.
**26 tests passed on my machine.**

#### 4 · Reject the first version as too simple
**What I asked for:** something better and different. Version 1 only did what the brief listed, and most
submissions will stop at "detect and alert".

**Result:** the agent became an *operator*, not only an *analyst*:
- a **threat score** for each person or vehicle, with the evidence behind every point
- alerts **grouped into incidents**, one story each
- an **autonomy policy**: drone-only, reversible actions run on their own; anything that affects people (speaker,
  police, fire services, gate) waits for a human; flight safety always comes first

#### 5 · My product idea: work with any drone
**What I asked for:** support for older and third-party drones, not only drones with a native integration. I also
asked for a dashboard that a non-technical operator can read.

**Why:** customers already own mixed fleets. If the agent only works with new drones, every older drone is a blind spot.

**Result:** an adapter layer for DJI `.SRT` files, CSV flight logs or video only. A missing field switches off only
the rules that need it. Plus a *Drone sources* page, and a dashboard rebuilt around plain-English pages.

#### 6 · Insist on real video, not just a simulation
**What I asked for:** I felt the project was not complete without parsing real footage, so I took the one-time
24-hour extension to build it.

**Result:** keyframe sampling (a frame is kept only when the scene changes, so 71% fewer AI calls), Gemini vision
descriptions, real clips on the *Footage* page, and uploads of any clip on the live app.

#### 7 · Catch the AI's mistakes
**What I caught:**
- The offline scan called a garden lamp a fire and missed the person walking past. I pushed until it was rebuilt
  around motion, and that clip is now a test.
- A trespasser was reported as something else. I made it a person-at-night alert.
- One person showed up as three incidents. I asked for one incident per person per clip.
- A flood clip was headed "Fire / smoke". Now each hazard type gets its own heading and actions.

#### 8 · No hard-coded answers
**What I asked for:** no rules written just to make the demo clips pass. A clip the agent has never seen must work too.

**Result:** behaviour words, weapons and hazard types live in `config/property.json`. The vision prompt takes any
action or hazard, and the camera zone and clock are guessed when you do not set them. New tests cover situations
no sample clip contains: a daytime break-in, a knife, a flood.

#### 9 · Make it hold up in a live demo
**What I asked for:** the demo must never break on a reviewer's screen. I gave the app several API keys.

**Result:** the app moves to the next key when one runs out of quota, falls back to an offline scan when all are
spent, and every report says whether the AI or the template wrote its summary. Incident reports download as PDF.

#### 10 · Operator tools
**What I asked for:** alerts on the live map and a history of every action.

**Result:** red alert ticks on the map timeline, running alert and action logs you can click to jump back, and an
*Action history* page that records why each action happened and when a person approved it.

#### 11 · How I ran the work in Claude Code
- Kept my private notes and planning files out of the public repo.
- Had it re-check every number in my report against the running code.
- Reviewed each change, and committed only when I said so.

---

### What is mine and what is the AI's

| | |
|---|---|
| **Mine** | The direction at every step, rejecting the first version, the any-drone idea, insisting on real video, catching wrong outputs (lamp as fire, one person as three, flood as fire), the no-hard-coding rule, and testing it on my own machine |
| **AI's** | Writing the code, tests and dashboard; first drafts of rules, weights and the action playbook, which I reviewed |
| **Limits I know about** | The vision model describes the same person a little differently from frame to frame; one test clip is AI-generated and labelled as such; the free AI tier allows only a few calls a day |

**69 tests pass** (`python -m pytest -q`).
