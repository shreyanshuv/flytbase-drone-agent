"""Incident report: the agent's findings written up for a guard or the property owner.

Built from the agent's own records (alerts, incidents, actions), so every line is traceable.
The one-sentence summary is LLM-written when a key is configured, a fixed template otherwise.
"""
from __future__ import annotations

from datetime import datetime

from .pipeline import SecurityAgent
from .qa import summarize_ex
from .threat import Incident

STATUS_WORD = {"executed": "done automatically", "approved": "approved by operator",
               "rejected": "rejected by operator", "pending": "WAITING FOR A HUMAN", "overridden": "overridden"}


def incident_actions(agent: SecurityAgent, inc: Incident) -> list:
    """Actions the planner took for the alerts inside one incident."""
    return [a for a in agent.planner.actions
            if any(a.ts == al.ts and a.alert_rule == al.rule_id and a.entity_id == al.entity_id for al in inc.alerts)]


def compress_timeline(timeline: list[tuple[datetime, str]]) -> list[tuple[datetime, datetime, str, int]]:
    """Merge back-to-back repeats ("fire at backyard" on 8 keyframes) into one step with a count."""
    out: list[tuple[datetime, datetime, str, int]] = []
    for t, text in timeline:
        if out and out[-1][2] == text:
            start, _, _, n = out[-1]
            out[-1] = (start, t, text, n + 1)
        else:
            out.append((t, t, text, 1))
    return out


def step_text(start: datetime, end: datetime, text: str, n: int, fmt: str = "%H:%M:%S") -> str:
    when = start.strftime(fmt) if start.strftime(fmt) == end.strftime(fmt) else \
        f"{start.strftime(fmt)}–{end.strftime(fmt)}"
    return f"{when} {text}" + (f" (seen in {n} frames)" if n > 1 else "")


def _hm(t: datetime) -> str:
    return t.strftime("%H:%M:%S")


def _clock(iso: str | None) -> str:
    return datetime.fromisoformat(iso).strftime("%d %b %H:%M") if iso else "-"


def incident_section(agent: SecurityAgent, n: int, inc: Incident) -> list[str]:
    lines = [f"### {n}. [{inc.severity.upper()}] {inc.title}",
             f"{_hm(inc.start)} – {_hm(inc.end)} · {inc.category} · {len(inc.alerts)} alert(s)"
             + (f" · risk {inc.risk}/100" if inc.category == "security" else ""), "", "**What happened**"]
    lines += [f"- {step_text(*step)}" for step in compress_timeline(inc.timeline)]
    acts = incident_actions(agent, inc)
    if acts:
        lines += ["", "**What the agent did**"]
        same: dict[tuple, int] = {}
        for a in acts:
            key = (a.name, a.autonomy, STATUS_WORD.get(a.status, a.status), a.detail)
            same[key] = same.get(key, 0) + 1
        lines += [f"- {name} ({auto}, {status}): {detail}" + (f" (x{n})" if n > 1 else "")
                  for (name, auto, status, detail), n in same.items()]
    if inc.alerts:
        lines += ["", "**Recommended next step**", f"- {inc.alerts[0].recommendation}"]
    return lines + [""]


def build_report(agent: SecurityAgent, title: str, source_note: str, client=None, model: str = "gpt-4o-mini",
                 generated: datetime | None = None, summary: tuple[str, str] | None = None) -> str:
    """summary = (text, written by); pass one already computed to avoid spending AI quota again."""
    text, by = summary or summarize_ex(agent.index, client, model)
    stats = agent.index.stats()
    incidents = agent.incidents()
    pending = [a for a in agent.planner.actions if a.status == "pending"]
    lines = [f"# Incident report: {title}", "",
             f"Generated {(generated or datetime.now()):%d %b %Y %H:%M} · Source: {source_note}",
             f"Footage {_clock(stats['feed_start'])} → {_clock(stats['feed_end'])} · {stats['frames']} frames analysed",
             "", "## Summary", text, "", f"_Summary written by: {by}. Alerts and actions below come from fixed rules._", "",
             f"- Incidents: {len(incidents)} (from {len(agent.alerts)} alerts)",
             f"- Decisions waiting for a human: {len(pending)}", ""]
    if incidents:
        lines.append("## Incidents, most serious first")
        for n, inc in enumerate(incidents, start=1):
            lines += incident_section(agent, n, inc)
    else:
        lines += ["## Incidents", "No rule was broken in this footage.", ""]
    lines += ["---", "Alerts are decided by fixed rules (config/property.json); the vision step only describes "
              "frames. Actions that affect people are never taken automatically."]
    return "\n".join(lines)
