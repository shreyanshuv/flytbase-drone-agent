"""Action history: every action the agent took or proposed, with why, who decided and which incident."""
from __future__ import annotations

from .actions import Action
from .pipeline import SecurityAgent
from .report import incident_actions

WHO = {"auto": "Drone (on its own)", "notify": "Drone (sent a message)", "approval": "Needs a person"}
OUTCOME = {"executed": "Done", "pending": "Waiting for you", "approved": "Approved by you",
           "rejected": "Rejected by you", "overridden": "Cancelled (flight safety first)"}


def incident_of(agent: SecurityAgent) -> dict[int, str]:
    """action_id -> '#id title' of the incident that action belongs to."""
    out: dict[int, str] = {}
    for inc in agent.incidents():
        for act in incident_actions(agent, inc):
            out.setdefault(act.action_id, f"#{inc.incident_id} {inc.title}")
    return out


def history_row(act: Action, incident: str = "") -> dict:
    return {"id": act.action_id, "time": act.ts.strftime("%d %b %H:%M:%S"), "action": act.name,
            "who": WHO.get(act.autonomy, act.autonomy), "outcome": OUTCOME.get(act.status, act.status),
            "why": act.reason or act.alert_rule, "detail": act.detail, "drone_mode": act.mode or "",
            "incident": incident,
            "decided_at": act.decided_at.strftime("%H:%M:%S") if act.decided_at else ""}


def action_history(agent: SecurityAgent, newest_first: bool = True) -> list[dict]:
    """One row per action, in the order the agent took them (newest first by default)."""
    inc = incident_of(agent)
    rows = [history_row(a, inc.get(a.action_id, "")) for a in sorted(agent.planner.actions, key=lambda a: (a.ts, a.action_id))]
    return rows[::-1] if newest_first else rows
