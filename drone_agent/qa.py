"""Follow-up questions over the index.

With an LLM key: a tool-calling agent. The model never sees the raw video log; it calls
query tools (search, alerts, entity history, overview) and answers from their results.
That keeps the context small however long the footage gets.

Without a key: a deterministic intent router over the same tools, so the deployed demo
still answers the common questions.
"""
from __future__ import annotations

import json
import re
from datetime import datetime

from .index import FrameIndex

SEVERITY_WORDS = ["critical", "high", "medium", "low"]


def _hm(iso: str) -> str:
    return datetime.fromisoformat(iso).strftime("%H:%M")


class QueryTools:
    def __init__(self, index: FrameIndex, agent=None):
        self.index, self.agent = index, agent

    def list_incidents(self):
        if self.agent is None:
            return []
        out = []
        from .report import incident_actions  # local: report imports qa
        for inc in self.agent.incidents():
            acts = incident_actions(self.agent, inc)
            out.append({"incident": inc.incident_id, "title": inc.title, "severity": inc.severity,
                        "risk_score": inc.risk, "from": _hm(inc.start.isoformat()), "to": _hm(inc.end.isoformat()),
                        "story": inc.narrative,
                        "drone_actions_taken": list(dict.fromkeys(a.name for a in acts if a.status == "executed")),
                        "awaiting_approval": list(dict.fromkeys(a.name for a in acts if a.status == "pending"))})
        return out

    def search_detections(self, object_query=None, kind=None, zone=None, start_time=None, end_time=None, limit=40):
        rows = self.index.search(object_query, kind=kind, zone=zone, start=start_time, end=end_time, limit=limit)
        return [{"time": _hm(r["ts"]), "frame": r["frame_id"], "object": r["label"], "action": r["action"],
                 "zone": r["zone"], "entity_id": r["entity_id"]} for r in rows]

    def list_alerts(self, severity=None, category=None, start_time=None, end_time=None):
        rows = self.index.alerts(severity=severity, category=category, start=start_time, end=end_time)
        return [{"time": _hm(r["ts"]), "severity": r["severity"], "title": r["title"], "message": r["message"],
                 "recommendation": r["recommendation"]} for r in rows]

    def entity_history(self, query):
        out = []
        for e in self.index.find_entities(query):
            out.append({"entity_id": e["entity_id"], "label": e["label"], "known": bool(e["known"]),
                        "known_as": e["known_name"], "times_entered": e["entries"], "separate_visits": e["episodes"],
                        "sightings": e["sightings"],
                        "visits": [f"{_hm(s)}-{_hm(t)} at {', '.join(x.replace('_', ' ') for x in z)}"
                                   for s, t, z in e["episode_log"]]})
        return out

    def get_overview(self):
        return self.index.stats()

    def frames_between(self, start_time, end_time):
        return [{"frame": f["frame_id"], "time": _hm(f["ts"]), "zone": f["zone"], "description": f["description"],
                 "alerts": f["n_alerts"]} for f in self.index.frames(start_time, end_time)]


TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "list_incidents",
        "description": "Incidents (alerts fused per entity) ranked by severity and risk score, with the story, "
                       "actions the drone already took and actions awaiting human approval. Use for 'what is the "
                       "biggest threat', 'what happened tonight', 'what should I do'.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "search_detections",
        "description": "Search indexed object detections. Use for 'show all truck events', 'people near the gate', etc.",
        "parameters": {"type": "object", "properties": {
            "object_query": {"type": "string", "description": "Free text such as 'truck', 'blue car', 'person hoodie'"},
            "kind": {"type": "string", "enum": ["vehicle", "person", "animal", "hazard", "object"]},
            "zone": {"type": "string", "enum": ["main_gate", "driveway", "garage", "backyard", "perimeter_north", "dock"]},
            "start_time": {"type": "string", "description": "HH:MM"},
            "end_time": {"type": "string", "description": "HH:MM"}}}}},
    {"type": "function", "function": {
        "name": "list_alerts", "description": "List raised alerts, optionally filtered.",
        "parameters": {"type": "object", "properties": {
            "severity": {"type": "string", "enum": SEVERITY_WORDS},
            "category": {"type": "string", "enum": ["security", "safety"]},
            "start_time": {"type": "string"}, "end_time": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "entity_history",
        "description": "Visit history for a tracked entity (how many times it entered, when it was seen).",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_overview", "description": "Counts of frames, entities and alerts, and the list of entities.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "frames_between", "description": "Raw frame descriptions between two clock times.",
        "parameters": {"type": "object", "properties": {"start_time": {"type": "string"}, "end_time": {"type": "string"}},
                       "required": ["start_time", "end_time"]}}},
]


class QAAgent:
    def __init__(self, index: FrameIndex, property_name: str, client=None, model: str = "gpt-4o-mini", agent=None):
        self.tools = QueryTools(index, agent)
        self.index, self.property_name, self.client, self.model = index, property_name, client, model

    def ask(self, question: str) -> tuple[str, list[dict]]:
        if self.client is not None:
            try:
                return self._ask_llm(question)
            except Exception as exc:  # fall back rather than break the demo
                answer, trace = self._ask_offline(question)
                trace.insert(0, {"tool": "llm_error", "args": {}, "result": str(exc)[:200]})
                return answer, trace
        return self._ask_offline(question)

    # ---------- LLM tool-calling loop ----------
    def _ask_llm(self, question: str) -> tuple[str, list[dict]]:
        stats = self.index.stats()
        system = (
            f"You are the analyst for a drone security agent watching {self.property_name}. "
            f"The footage runs from {stats['feed_start']} to {stats['feed_end']} (it crosses midnight). "
            "Answer only from tool results; never invent sightings. Use HH:MM times. "
            "If the tools return nothing relevant, say so. Be concise: 1-4 sentences or a short list. "
            "When asked about risk or what to do, include the recommendation from the alerts. "
            "If the user just greets you or asks what you can do, reply in one friendly sentence and suggest "
            "two example questions about the footage.")
        messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
        trace = []
        for _ in range(5):
            resp = self.client.chat.completions.create(model=self.model, messages=messages, tools=TOOL_SPECS,
                                                       temperature=0)
            msg = resp.choices[0].message
            if not msg.tool_calls:
                return (msg.content or "").strip(), trace
            messages.append({"role": "assistant", "content": msg.content or "",
                             "tool_calls": [tc.model_dump() for tc in msg.tool_calls]})
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments or "{}")
                result = getattr(self.tools, tc.function.name)(**args)
                trace.append({"tool": tc.function.name, "args": args, "result": result})
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)[:6000]})
        return "I could not finish answering within the tool-call budget.", trace

    # ---------- deterministic fallback ----------
    def _ask_offline(self, question: str) -> tuple[str, list[dict]]:
        q = question.lower()
        trace: list[dict] = []
        if SMALL_TALK.match(q):
            return (f"Hi! I answer questions about the drone footage at {self.property_name}. "
                    f"Right now: {summarize(self.index)}\n\n{EXAMPLES}"), trace

        def call(name, **args):
            result = getattr(self.tools, name)(**args)
            trace.append({"tool": name, "args": args, "result": result})
            return result

        clocks = re.findall(r"\b(\d{1,2}:\d{2})\b", q)

        if self.tools.agent is not None and any(w in q for w in ("threat", "risk", "incident", "danger", "worst",
                                                                  "biggest", "should i do", "what should")):
            rows = call("list_incidents")
            if not rows:
                return "No incidents.", trace
            lines = []
            for r in rows[:5]:
                risk = f", risk {r['risk_score']}" if r["risk_score"] else ""
                span = r["from"] if r["from"] == r["to"] else f"{r['from']}-{r['to']}"
                line = f"- #{r['incident']} [{r['severity'].upper()}{risk}] {r['title']} ({span})"
                if r["drone_actions_taken"]:
                    line += f". Drone did: {', '.join(r['drone_actions_taken'])}"
                if r["awaiting_approval"]:
                    line += f". Needs your approval: {', '.join(r['awaiting_approval'])}"
                lines.append(line)
            return "Incidents ranked by severity and risk:\n" + "\n".join(lines), trace

        if any(w in q for w in ("alert", "suspicious", "emergenc", "recommend")):
            sev = next((s for s in SEVERITY_WORDS if s in q), None)
            cat = "safety" if "safety" in q or "drone" in q else ("security" if "security" in q else None)
            rows = call("list_alerts", severity=sev, category=cat,
                        start_time=clocks[0] if clocks else None, end_time=clocks[1] if len(clocks) > 1 else None)
            if not rows:
                return "No alerts match that.", trace
            lines = [f"- {r['time']} [{r['severity'].upper()}] {r['message']}" for r in rows]
            if "recommend" in q or "what should" in q:
                lines = [f"- {r['time']} {r['title']}: {r['recommendation']}" for r in rows]
            return f"{len(rows)} alert(s):\n" + "\n".join(lines), trace

        if any(w in q for w in ("how many times", "how often", "visits", "visited", "enter", "come", "came")):
            subject = re.sub(r"\b(how many times|how often|did|does|the|entered|enter|come|came|visits|visited|visit|"
                             r"today|property|in|into)\b|\?", " ", q)
            rows = call("entity_history", query=subject)
            if not rows:
                return "Insufficient information: no tracked entity matches that description.", trace
            parts = []
            for e in rows:
                known = f" (known: {e['known_as']})" if e["known"] else ""
                parts.append(f"{e['label']}{known} entered {e['times_entered']} time(s) and was seen in "
                             f"{e['separate_visits']} separate visit(s): {'; '.join(e['visits'])}.")
            return " ".join(parts), trace

        if any(w in q for w in ("what objects", "which objects", "what was in", "what did", "list objects",
                                "what was seen", "who was")):
            stats = call("get_overview")
            return f"Objects tracked in the video: {', '.join(stats['entities'])}.", trace

        if clocks:
            start = clocks[0]
            end = clocks[1] if len(clocks) > 1 else None
            if end is None:
                h, m = (int(x) for x in start.split(":"))
                end = f"{h:02d}:{min(m + 10, 59):02d}"
            rows = call("frames_between", start_time=start, end_time=end)
            if not rows:
                return f"No frames between {start} and {end}.", trace
            return "\n".join(f"- {r['time']} ({r['zone']}): {r['description']}" for r in rows), trace

        if any(w in q for w in ("summar", "what happened", "overview")):
            return summarize(self.index), trace

        rows = call("search_detections", object_query=question)
        if not rows:
            return ("I couldn't find that in the footage. I only answer from what the drone recorded, "
                    f"so I won't guess.\n\n{EXAMPLES}"), trace
        lines = [f"- {r['time']} {r['object']} at {r['zone'].replace('_', ' ')} ({r['action'] or 'seen'})" for r in rows]
        return f"{len(rows)} matching event(s):\n" + "\n".join(lines), trace


SMALL_TALK = re.compile(r"^\s*(hi+|hello|hey+|yo|namaste|good (morning|afternoon|evening|night)|help|"
                        r"thanks?|thank you|ok(ay)?|what can you do|who are you)\b[\s!?.]*")
EXAMPLES = ("Try: \"What is the biggest threat tonight?\", \"Was anyone in the backyard?\", "
            "\"What happened between 23:45 and 00:05?\" or \"Show all truck events\".")


def summarize(index: FrameIndex, client=None, model: str = "gpt-4o-mini") -> str:
    """One-sentence summary of the whole video."""
    return summarize_ex(index, client, model)[0]


def summarize_ex(index: FrameIndex, client=None, model: str = "gpt-4o-mini") -> tuple[str, str]:
    """(summary, who wrote it): the AI model when a key works, otherwise the fixed template."""
    stats = index.stats()
    alerts = index.alerts()
    order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    top = sorted(alerts, key=lambda a: (order.get(a["severity"], 9), a["category"] != "security", a["ts"]))[:3]
    if client is not None:
        try:
            facts = {"stats": stats, "top_alerts": [a["message"] for a in top]}
            resp = client.chat.completions.create(
                model=model, temperature=0,
                messages=[{"role": "system", "content": "Write ONE sentence (max 45 words) summarising this drone "
                                                         "security footage for the property owner. Use only the facts given."},
                          {"role": "user", "content": json.dumps(facts)}])
            used = getattr(client, "last_used", None)
            return resp.choices[0].message.content.strip(), f"AI ({used[1] if used else model})"
        except Exception:
            pass
    kinds = stats["entities_by_kind"]
    start, end = _hm(stats["feed_start"]), _hm(stats["feed_end"])
    worst = "; the most serious: " + ", ".join(dict.fromkeys(a["title"].lower() for a in top)) if top else ""
    return (f"Between {start} and {end} the drone indexed {stats['frames']} frames, tracked "
            f"{kinds.get('vehicle', 0)} vehicles and {kinds.get('person', 0)} people, and raised "
            f"{len(alerts)} alerts{worst}."), "fixed template (no AI key, or the AI was unavailable)"
