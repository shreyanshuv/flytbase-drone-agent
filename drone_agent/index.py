"""Frame-by-frame index in SQLite (+ FTS5 for object search).

Tables: frames, detections, entities, alerts, logs, and detections_fts.
Queryable by time range ("23:45" to "00:05") and by object ("truck", "person in hoodie").
"""
from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timedelta

from .memory import Entity
from .models import Alert, Detection, Frame, LogEntry

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS frames (
    frame_id INTEGER PRIMARY KEY, ts TEXT NOT NULL, zone TEXT, description TEXT, source TEXT, image_path TEXT,
    lat REAL, lon REAL, altitude_m REAL, battery_pct REAL, wind_mps REAL);
CREATE TABLE IF NOT EXISTS detections (
    det_id INTEGER PRIMARY KEY AUTOINCREMENT, frame_id INTEGER, ts TEXT, kind TEXT, category TEXT, label TEXT,
    color TEXT, make TEXT, model TEXT, clothing TEXT, role TEXT, action TEXT, zone TEXT, entity_id INTEGER,
    confidence REAL, attributes TEXT);
CREATE TABLE IF NOT EXISTS entities (
    entity_id INTEGER PRIMARY KEY, kind TEXT, category TEXT, label TEXT, known INTEGER, known_name TEXT,
    first_seen TEXT, last_seen TEXT, sightings INTEGER, episodes INTEGER, entries INTEGER, episode_log TEXT);
CREATE TABLE IF NOT EXISTS alerts (
    alert_id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, frame_id INTEGER, rule_id TEXT, title TEXT, severity TEXT,
    category TEXT, message TEXT, recommendation TEXT, zone TEXT, entity_id INTEGER);
CREATE TABLE IF NOT EXISTS logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, frame_id INTEGER, message TEXT, kind TEXT, zone TEXT,
    entity_id INTEGER);
CREATE VIRTUAL TABLE IF NOT EXISTS detections_fts USING fts5(
    label, category, kind, color, make, model, clothing, zone, action, clause, det_id UNINDEXED);
CREATE INDEX IF NOT EXISTS idx_frames_ts ON frames(ts);
CREATE INDEX IF NOT EXISTS idx_det_ts ON detections(ts);
CREATE INDEX IF NOT EXISTS idx_det_entity ON detections(entity_id);
"""

# query words -> index vocabulary
SYNONYMS = {
    "trucks": "truck", "pickup": "truck", "pickups": "truck", "cars": "car", "sedan": "car", "vehicles": "vehicle",
    "people": "person", "persons": "person", "human": "person", "humans": "person", "man": "person",
    "men": "person", "woman": "person", "women": "person", "intruder": "person", "intruders": "person",
    "suvs": "suv", "vans": "van", "animals": "animal", "dogs": "dog", "flames": "fire", "gate": "gate",
    "f-150": "f150", "hoodies": "hoodie", "anyone": "person", "someone": "person", "anybody": "person",
    "somebody": "person",
}
STOPWORDS = {"show", "all", "any", "the", "a", "an", "of", "me", "events", "event", "frames", "frame", "what", "were",
             "was", "list", "find", "with", "at", "in", "on", "and", "or", "seen", "spotted", "every", "did", "is",
             "are", "there", "which", "when", "times", "time", "today", "video", "objects", "object", "near", "around",
             "by", "from", "to", "for", "near", "close", "anything", "something", "has", "have", "been"}


def _iso(ts: datetime) -> str:
    return ts.isoformat(timespec="seconds")


class FrameIndex:
    def __init__(self, path: str = ":memory:"):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    # ---------- writes ----------
    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, value))

    def get_meta(self, key: str) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None

    def add_frame(self, f: Frame) -> None:
        t = f.telemetry
        self.conn.execute(
            "INSERT OR REPLACE INTO frames VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (f.frame_id, _iso(f.ts), t.zone, f.description, f.source, f.image_path, t.lat, t.lon, t.altitude_m,
             t.battery_pct, t.wind_mps))
        if self.get_meta("feed_start") is None or _iso(f.ts) < self.get_meta("feed_start"):
            self.set_meta("feed_start", _iso(f.ts))
        if self.get_meta("feed_end") is None or _iso(f.ts) > self.get_meta("feed_end"):
            self.set_meta("feed_end", _iso(f.ts))

    def add_detection(self, d: Detection, f: Frame) -> int:
        cur = self.conn.execute(
            "INSERT INTO detections (frame_id, ts, kind, category, label, color, make, model, clothing, role, action,"
            " zone, entity_id, confidence, attributes) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (f.frame_id, _iso(f.ts), d.kind, d.category, d.label, d.color, d.make, d.model, d.clothing, d.role,
             d.action, d.zone, d.entity_id, d.confidence, json.dumps(d.attributes)))
        det_id = cur.lastrowid
        self.conn.execute(
            "INSERT INTO detections_fts VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (d.label, d.category, d.kind, d.color or "", d.make or "", d.model or "", d.clothing or "",
             d.zone.replace("_", " "), d.action or "", d.text or "", det_id))
        return det_id

    def upsert_entity(self, e: Entity) -> None:
        log = [[_iso(ep.start), _iso(ep.end), ep.zones] for ep in e.episodes]
        self.conn.execute(
            "INSERT OR REPLACE INTO entities VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (e.entity_id, e.kind, e.category, e.label, int(e.known), e.known_name, _iso(e.first_seen),
             _iso(e.last_seen), e.sightings, len(e.episodes), len(e.entries), json.dumps(log)))

    def add_alert(self, a: Alert) -> None:
        self.conn.execute(
            "INSERT INTO alerts (ts, frame_id, rule_id, title, severity, category, message, recommendation, zone,"
            " entity_id) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (_iso(a.ts), a.frame_id, a.rule_id, a.title, a.severity, a.category, a.message, a.recommendation, a.zone,
             a.entity_id))

    def add_log(self, entry: LogEntry) -> None:
        self.conn.execute(
            "INSERT INTO logs (ts, frame_id, message, kind, zone, entity_id) VALUES (?,?,?,?,?,?)",
            (_iso(entry.ts), entry.frame_id, entry.message, entry.kind, entry.zone, entry.entity_id))

    def commit(self) -> None:
        self.conn.commit()

    # ---------- time helpers ----------
    def resolve_time(self, value: str | None) -> str | None:
        """Accept ISO datetimes or clock times like '23:45' / '00:01' (mapped onto the feed's timeline)."""
        if not value:
            return None
        value = value.strip()
        if re.fullmatch(r"\d{1,2}:\d{2}", value):
            start = self.get_meta("feed_start")
            if not start:
                return None
            base = datetime.fromisoformat(start)
            h, m = (int(x) for x in value.split(":"))
            candidate = base.replace(hour=h, minute=m, second=0)
            if candidate < base.replace(second=0) - timedelta(minutes=1):
                candidate += timedelta(days=1)
            return _iso(candidate)
        return _iso(datetime.fromisoformat(value))

    # ---------- queries ----------
    @staticmethod
    def _fts_query(text: str) -> str | None:
        tokens = []
        for raw in re.findall(r"[a-z0-9\-]+", text.lower()):
            word = SYNONYMS.get(raw, raw)
            if word in STOPWORDS or len(word) < 2:
                continue
            if word.endswith("s") and len(word) > 3 and word not in ("bus", "glass"):
                word = SYNONYMS.get(word, word[:-1])
            tokens.append(f'"{word.replace(chr(34), "")}"*')
        return " AND ".join(tokens) if tokens else None

    def search(self, query: str | None = None, *, kind: str | None = None, zone: str | None = None,
               start: str | None = None, end: str | None = None, limit: int = 200) -> list[dict]:
        sql = ["SELECT d.*, f.description, f.image_path FROM detections d JOIN frames f ON f.frame_id = d.frame_id"]
        where, params = [], []
        fts = self._fts_query(query) if query else None
        if query and fts:
            where.append("d.det_id IN (SELECT det_id FROM detections_fts WHERE detections_fts MATCH ?)")
            params.append(fts)
        if kind:
            where.append("d.kind = ?")
            params.append(kind)
        if zone:
            where.append("d.zone = ?")
            params.append(zone)
        s, e = self.resolve_time(start), self.resolve_time(end)
        if s:
            where.append("d.ts >= ?")
            params.append(s)
        if e:
            where.append("d.ts <= ?")
            params.append(e)
        if where:
            sql.append("WHERE " + " AND ".join(where))
        sql.append("ORDER BY d.ts LIMIT ?")
        params.append(limit)
        return [dict(r) for r in self.conn.execute(" ".join(sql), params)]

    def frames(self, start: str | None = None, end: str | None = None, limit: int = 500) -> list[dict]:
        s, e = self.resolve_time(start), self.resolve_time(end)
        sql = ("SELECT f.*, (SELECT COUNT(*) FROM detections d WHERE d.frame_id=f.frame_id) AS n_detections,"
               " (SELECT group_concat(label, ', ') FROM detections d WHERE d.frame_id=f.frame_id) AS objects,"
               " (SELECT COUNT(*) FROM alerts a WHERE a.frame_id=f.frame_id) AS n_alerts FROM frames f")
        where, params = [], []
        if s:
            where.append("f.ts >= ?")
            params.append(s)
        if e:
            where.append("f.ts <= ?")
            params.append(e)
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY f.ts LIMIT ?"
        params.append(limit)
        return [dict(r) for r in self.conn.execute(sql, params)]

    def alerts(self, severity: str | None = None, start: str | None = None, end: str | None = None,
               category: str | None = None) -> list[dict]:
        sql, params, where = "SELECT * FROM alerts", [], []
        if severity:
            where.append("severity = ?")
            params.append(severity)
        if category:
            where.append("category = ?")
            params.append(category)
        s, e = self.resolve_time(start), self.resolve_time(end)
        if s:
            where.append("ts >= ?")
            params.append(s)
        if e:
            where.append("ts <= ?")
            params.append(e)
        if where:
            sql += " WHERE " + " AND ".join(where)
        return [dict(r) for r in self.conn.execute(sql + " ORDER BY ts", params)]

    def logs(self, limit: int = 1000) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM logs ORDER BY ts, log_id LIMIT ?", (limit,))]

    def entities(self, kind: str | None = None) -> list[dict]:
        sql, params = "SELECT * FROM entities", []
        if kind:
            sql += " WHERE kind = ?"
            params.append(kind)
        rows = [dict(r) for r in self.conn.execute(sql + " ORDER BY first_seen", params)]
        for r in rows:
            r["episode_log"] = json.loads(r["episode_log"] or "[]")
        return rows

    def find_entities(self, text: str) -> list[dict]:
        """Entities whose detections match the text (re-uses the FTS synonyms)."""
        ids = {r["entity_id"] for r in self.search(text, limit=1000)}
        return [e for e in self.entities() if e["entity_id"] in ids]

    def stats(self) -> dict:
        q = lambda sql: self.conn.execute(sql).fetchall()  # noqa: E731
        return {
            "feed_start": self.get_meta("feed_start"),
            "feed_end": self.get_meta("feed_end"),
            "frames": q("SELECT COUNT(*) c FROM frames")[0]["c"],
            "detections": q("SELECT COUNT(*) c FROM detections")[0]["c"],
            "entities_by_kind": {r["kind"]: r["c"] for r in q("SELECT kind, COUNT(*) c FROM entities GROUP BY kind")},
            "alerts_by_severity": {r["severity"]: r["c"] for r in q("SELECT severity, COUNT(*) c FROM alerts GROUP BY severity")},
            "entities": [f"{r['label']}{' (known)' if r['known'] else ''}" for r in q("SELECT label, known FROM entities ORDER BY first_seen")],
        }
