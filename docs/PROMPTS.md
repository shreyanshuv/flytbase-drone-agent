### Tool

I built this with **Claude**, Anthropic's AI assistant, working in one long chat that could run code and see my
laptop folder. I directed the work and the AI wrote the code. Below is every prompt I gave, as I typed it, what
came back, and what I decided.

---

#### 1 · Framing the problem
> *Shared the job description, my resume and the assignment PDF.* "i applies to this … got an assignment"

**What came back:** a read of how the assignment is graded. It is the deployed link, report and video, and the
code is not reviewed. It also gave a time plan and one design idea to defend: **the LLM describes, deterministic
rules decide.** It also pointed out that the brief's example ("a blue F150 entered **twice**") means the agent
needs memory across frames, not frame-by-frame detection.

**My decision:** start building the core straight away.

#### 2 · Core build
> "HI LETS START"

**What came back:** the first working version. A simulated 22-hour day (69 snapshots with telemetry), a text
perception parser, entity memory (visits, entries, dwell time), 7 security rules and 4 drone-safety rules with
de-duplication, a SQLite + full-text frame index, a Q&A agent with an offline fallback, a dashboard and 26 tests.

#### 3 · Running it myself
> "WHT TO DO WITH IT?" · "CHECK" · *pasted my terminal output*

**What happened:** I extracted it and ran it on my Windows laptop. `streamlit` was not on my PATH, so the fix was
`python -m streamlit run app.py`. **26 tests passed on my machine.**

#### 4 · Pushing past the obvious
> "WHY IS IT SO SIMPLE ? MAKE IT BETTER AND LIL DIFFERENT"

**Why I asked:** version 1 only did what the brief listed. Most submissions will stop at detection plus a list of alerts.

**What came back:** the agent became an *operator*, not just an *analyst*:
- a **cumulative threat score** per person or vehicle, with an evidence chain
- alerts **fused into incidents** that tell one story each
- an **action planner** with an autonomy policy: drone-only, reversible actions run automatically; anything that
  affects people (speaker, police, fire services) waits for a human; flight safety overrides security
- a mission-control map. 33 tests.

#### 5 · Real footage
> "WHERE DO WE UPLOAD THE FOOTAGE?"

**What came back:** real video is processed offline once (keyframe sampling → vision LLM → feed file) so the
deployed app never makes live AI calls during review. The vision-LLM output parsing was hardened for providers
that reject strict JSON mode.

#### 6 · My product idea + making it usable
> "…we can get the video or the information like images or video from the older generation drones or the existing
> drones and feed that info in our system… not only for the supporting drones but also the previous drones too.
> Also I want you to make the dashboard a little more structured… a non-tech person can't really understand where
> to look for what…"

**Why:** FlytBase customers already own fleets. If the agent only works with drones that have a native
integration, every older or third-party drone is a blind spot.

**What came back:**
- an **adapter layer** that brings in DJI `.SRT` flight files, CSV flight logs, or video only, and turns them into
  the same frames the agent already understands
- **graceful degradation:** missing telemetry turns off only the rules that need it
- a legacy-DJI demo source and the *Drone sources* page with a capability table measured from the loaded data
- the dashboard reorganised into pages, with plain-English numbers, pop-up alerts, a floating *Ask the agent*
  button, and footage search that shows readable cards
- 39 tests.

---

### What is mine and what is the AI's

| | |
|---|---|
| **Mine** | Choosing what to build next at each step, rejecting the "too simple" first version, the idea of supporting older and third-party drones, the push for a non-technical user experience, running and checking it on my machine |
| **AI's** | Writing the code, tests and dashboard; first drafts of the rules, weights and action playbook, which I reviewed |
| **Not yet verified** | The vision-LLM path on a real clip and the LLM tool-calling Q&A were tested with mocks and the offline fallback, not against a live API |
