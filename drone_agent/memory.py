"""Entity memory: re-identify objects across frames and track visits, entries and dwell time.

This is what turns per-frame detections into statements like
"Blue Ford F150 entered twice today" or "person has been at the gate for 11 minutes".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

from .config import PropertyConfig
from .models import Detection, hhmm
from .perception import COLORS as COLOR_WORDS

MATCH_FIELDS = {
    "vehicle": ["category", "color", "make", "model"],
    "person": ["clothing", "role"],
}


@dataclass
class Episode:
    """One continuous period during which an entity was being observed."""
    start: datetime
    end: datetime
    zones: list[str] = field(default_factory=list)


@dataclass
class Entity:
    entity_id: int
    kind: str
    category: str
    label: str
    first_seen: datetime
    last_seen: datetime
    color: str | None = None
    make: str | None = None
    model: str | None = None
    clothing: str | None = None
    role: str | None = None
    known: bool = False
    known_name: str | None = None
    current_zone: str | None = None
    zone_since: datetime | None = None
    sightings: int = 0
    episodes: list[Episode] = field(default_factory=list)
    entries: list[datetime] = field(default_factory=list)

    def episode_summary(self, cfg: PropertyConfig) -> str:
        parts = []
        for ep in self.episodes:
            span = hhmm(ep.start) if ep.start == ep.end else f"{hhmm(ep.start)}-{hhmm(ep.end)}"
            parts.append(f"{span} ({', '.join(cfg.zone_name(z) for z in ep.zones)})")
        return "; ".join(parts)


@dataclass
class Observation:
    entity: Entity
    new_entity: bool
    new_episode: bool
    new_entry: bool
    dwell_s: float          # seconds continuously in the current zone during this episode
    episode_index: int


CONTINUITY_S = 60        # a person seen again within a minute is followed, even if described differently
DARK_TONES = {"black", "dark", "navy", "charcoal", "grey", "gray"}


def _palette(clothing: str | None) -> set[str]:
    """Colour words of a clothing description; dark tones count as one, because night footage blurs them."""
    words = set((clothing or "").lower().replace(",", " ").split())
    tones = {"dark" if w in DARK_TONES else w for w in words if w in DARK_TONES or w in COLOR_WORDS}
    return tones


class EntityTracker:
    def __init__(self, cfg: PropertyConfig):
        self.cfg = cfg
        self.entities: dict[int, Entity] = {}
        self._next_id = 1
        self.gap = timedelta(minutes=cfg.th["episode_gap_minutes"])

    # ---------- matching ----------
    @staticmethod
    def _score(entity: Entity, det: Detection) -> int:
        """-1 = incompatible; otherwise number of attributes that positively agree."""
        if entity.kind != det.kind:
            return -1
        if det.kind == "person" and (entity.role or None) != (det.role or None):
            return -1  # a guard and a courier in "uniform" are not the same person
        fields = MATCH_FIELDS.get(det.kind, ["category"])
        score = 0
        for name in fields:
            a, b = getattr(entity, name), getattr(det, name)
            if a and b:
                if name == "clothing":
                    if not (a == b or a in b or b in a):
                        return -1
                elif a.lower() != b.lower():
                    return -1
                score += 1
        return score

    def _match(self, det: Detection, ts: datetime) -> Entity | None:
        best, best_key = None, None
        for entity in self.entities.values():
            score = self._score(entity, det)
            if score < 0:
                continue
            if score == 0:
                # no positive evidence: only merge with something seen moments ago in the same zone
                if not (entity.current_zone == det.zone and ts - entity.last_seen <= self.gap):
                    continue
            key = (score, entity.last_seen)
            if best_key is None or key > best_key:
                best, best_key = entity, key
        return best or self._continuity_match(det, ts)

    def _continuity_match(self, det: Detection, ts: datetime) -> Entity | None:
        """Same stranger, new words: a vision model may call one person "black jacket" then "black hoodie"
        a few seconds later. Within CONTINUITY_S, if exactly one unknown person in matching colours was just
        seen, follow that person instead of inventing a second one. Vehicles stay strict (parked rows are
        genuinely different cars), and guards or other roles never merge."""
        if det.kind != "person" or det.role:
            return None
        want = _palette(det.clothing)
        recent = [e for e in self.entities.values()
                  if e.kind == "person" and not e.role and not e.known
                  and 0 <= (ts - e.last_seen).total_seconds() <= CONTINUITY_S
                  and (not want or not _palette(e.clothing) or want & _palette(e.clothing))]
        return recent[0] if len(recent) == 1 else None

    def _check_known(self, entity: Entity) -> None:
        for spec in self.cfg.known_entities:
            if spec.get("kind") != entity.kind:
                continue
            ok = True
            for name in ("category", "color", "make", "model", "role", "clothing"):
                if name in spec:
                    value = getattr(entity, name)
                    if not value or value.lower() != str(spec[name]).lower():
                        ok = False
                        break
            if ok:
                entity.known, entity.known_name = True, spec.get("name")
                return

    # ---------- main entry point ----------
    def observe(self, det: Detection, ts: datetime) -> Observation:
        entity = self._match(det, ts)
        new_entity = entity is None
        if new_entity:
            entity = Entity(entity_id=self._next_id, kind=det.kind, category=det.category, label=det.label,
                            first_seen=ts, last_seen=ts, color=det.color, make=det.make, model=det.model,
                            clothing=det.clothing, role=det.role)
            self._next_id += 1
            self.entities[entity.entity_id] = entity
            new_episode = True
        else:
            # enrich with any newly observed attributes
            for name in ("color", "make", "model", "clothing", "role"):
                if not getattr(entity, name) and getattr(det, name):
                    setattr(entity, name, getattr(det, name))
            if len(det.label) > len(entity.label):
                entity.label = det.label
            # a parked object re-observed in the same place is the same visit, however long the gap
            stationary_same_place = det.action == "parked" and entity.current_zone == det.zone
            new_episode = (ts - entity.last_seen) > self.gap and not stationary_same_place

        if not entity.known:
            self._check_known(entity)

        if new_episode:
            entity.episodes.append(Episode(start=ts, end=ts, zones=[det.zone]))
            entity.zone_since = ts
        else:
            ep = entity.episodes[-1]
            ep.end = ts
            if det.zone not in ep.zones:
                ep.zones.append(det.zone)
            if det.zone != entity.current_zone:
                entity.zone_since = ts

        entity.current_zone = det.zone
        entity.last_seen = ts
        entity.sightings += 1

        new_entry = det.action == "entering" and (not entity.entries or ts - entity.entries[-1] > self.gap)
        if new_entry:
            entity.entries.append(ts)

        dwell = (ts - (entity.zone_since or ts)).total_seconds()
        return Observation(entity=entity, new_entity=new_entity, new_episode=new_episode, new_entry=new_entry,
                           dwell_s=dwell, episode_index=len(entity.episodes) - 1)
