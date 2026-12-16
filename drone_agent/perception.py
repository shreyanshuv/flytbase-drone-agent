"""Perception: turn a frame (text description or image) into structured detections.

Two implementations share one normaliser (`make_detection`):
  * RuleBasedPerception - deterministic parser for text-described frames. Used for the
    simulated feed, for tests, and as the fallback when no LLM key is configured.
  * LLMPerception       - asks a (vision-)LLM for JSON, then normalises it the same way.
"""
from __future__ import annotations

import base64
import json
import re
from pathlib import Path

from .config import PropertyConfig
from .models import Detection, Frame

COLORS = ["black", "white", "silver", "grey", "gray", "red", "blue", "green", "yellow",
          "orange", "brown", "maroon", "golden"]
VEHICLE_CATEGORIES = {
    "pickup truck": "truck", "pickup": "truck", "truck": "truck", "lorry": "truck",
    "sedan": "car", "hatchback": "car", "car": "car", "suv": "suv", "jeep": "suv",
    "minivan": "van", "van": "van", "motorcycle": "motorcycle", "motorbike": "motorcycle",
    "scooter": "motorcycle", "bike": "motorcycle", "bus": "bus", "tractor": "tractor",
}
CATEGORY_DISPLAY = {"truck": "truck", "car": "car", "suv": "SUV", "van": "van",
                    "motorcycle": "motorcycle", "bus": "bus", "tractor": "tractor"}
MAKES = {"ford": "Ford", "honda": "Honda", "toyota": "Toyota", "maruti": "Maruti", "suzuki": "Suzuki",
         "hyundai": "Hyundai", "tata": "Tata", "mahindra": "Mahindra", "kia": "Kia"}
# model regex -> (model, implied make, implied category)
MODELS = {
    r"f-?150": ("F150", "Ford", "truck"), r"city": ("City", "Honda", "car"),
    r"swift": ("Swift", "Maruti", "car"), r"innova": ("Innova", "Toyota", "suv"),
    r"creta": ("Creta", "Hyundai", "suv"), r"nexon": ("Nexon", "Tata", "suv"),
    r"scorpio": ("Scorpio", "Mahindra", "suv"),
}
PERSON_NOUNS = {  # longest first matters
    "security guard": ("Security guard", "security guard"), "delivery person": ("Delivery person", "courier"),
    "courier": ("Courier", "courier"), "guard": ("Security guard", "security guard"),
    "intruder": ("Person", None), "individual": ("Person", None), "person": ("Person", None),
    "woman": ("Woman", None), "man": ("Man", None), "child": ("Child", None), "people": ("Group of people", None),
}
ANIMALS = ["dog", "cat", "cow", "monkey", "snake"]
HAZARDS = {"smoke": "Smoke", "fire": "Fire", "flames": "Fire", "flood": "Flooding", "water leak": "Water leak"}
CLOTHING_RE = re.compile(
    r"\b(?:in|wearing)\s+(?:a\s+|an\s+)?((?:[a-z]+\s+)?(?:hoodie|jacket|uniform|shirt|t-shirt|coat|raincoat|kurta|helmet))\b")
ACTIONS = [
    (r"\bclimb", "climbing"),
    (r"\b(exit|exiting|exits|leav|driving away|departing)", "exiting"),
    (r"\b(enter|entering|enters|entered|arriv)", "entering"),
    (r"\bparked\b", "parked"),
    (r"\b(stand|standing|stopped|waiting|idling|engine running|crouch|crouching|hiding)", "stationary"),
    (r"\b(walk|running|moving|passing|patrol|slowing|circling|carrying)", "moving"),
]


def _has_word(word: str, text: str) -> bool:
    return re.search(rf"\b{re.escape(word)}\b", text) is not None


def _norm_color(color: str | None) -> str | None:
    if not color:
        return None
    color = color.lower().strip()
    return "grey" if color == "gray" else color


def _action(low: str) -> str | None:
    for pattern, action in ACTIONS:
        if re.search(pattern, low):
            return action
    return None


def vehicle_label(color, make, model, category, attributes) -> str:
    parts = []
    if color:
        parts.append(color)
    if make:
        parts.append(make)
    if model:
        parts.append(model)
    else:
        if attributes.get("purpose") == "delivery":
            parts.append("delivery")
        parts.append(CATEGORY_DISPLAY.get(category, category or "vehicle"))
    label = " ".join(parts)
    return label[:1].upper() + label[1:]


def person_label(noun: str, clothing: str | None) -> str:
    return f"{noun} in {clothing}" if clothing else noun


def make_detection(kind: str, category: str | None, zone: str, *, color=None, make=None, model=None,
                   clothing=None, role=None, action=None, attributes=None, confidence=0.9, text="",
                   noun: str | None = None) -> Detection:
    """Single normalisation point used by both rule-based and LLM perception."""
    attributes = dict(attributes or {})
    kind = (kind or "object").lower()
    color = _norm_color(color)
    make = MAKES.get((make or "").lower(), make) if make else None
    if model:
        for pattern, (m_name, m_make, m_cat) in MODELS.items():
            if re.fullmatch(pattern, model.lower()):
                model, make, category = m_name, make or m_make, category or m_cat
                break
    if kind == "vehicle":
        category = VEHICLE_CATEGORIES.get((category or "").lower(), (category or "vehicle").lower())
        label = vehicle_label(color, make, model, category, attributes)
    elif kind == "person":
        category = "person"
        clothing = clothing.lower() if clothing else None
        if role and role.lower() in ("guard", "security guard", "security"):
            role = "security guard"
        label = person_label(noun or ("Security guard" if role == "security guard" else "Person"), clothing)
    elif kind == "hazard":
        category = (category or "hazard").lower().replace(" ", "_")
        label = category.replace("_", " ").capitalize()
    elif kind == "animal":
        category = (category or "animal").lower()
        label = category.capitalize()
    else:
        category = (category or "object").lower().replace(" ", "_")
        label = "Open gate" if category == "gate_open" else category.replace("_", " ").capitalize()
    action = re.sub(r"[\s-]+", "_", action.strip().lower()) if isinstance(action, str) and action.strip() else None
    if action in ("null", "none"):
        action = None
    return Detection(kind=kind, category=category, label=label, zone=zone, color=color, make=make, model=model,
                     clothing=clothing, role=role, action=action, attributes=attributes,
                     confidence=float(confidence), text=text)


class RuleBasedPerception:
    """Deterministic parser for frames described in text. One object per ';'-separated clause."""

    def __init__(self, cfg: PropertyConfig):
        self.cfg = cfg

    def perceive(self, frame: Frame) -> list[Detection]:
        return self.parse(frame.description, frame.telemetry.zone)

    def parse(self, text: str, default_zone: str) -> list[Detection]:
        detections = []
        for clause in text.split(";"):
            clause = clause.strip()
            if clause:
                det = self._parse_clause(clause, default_zone)
                if det:
                    detections.append(det)
        return detections

    def _parse_clause(self, clause: str, default_zone: str) -> Detection | None:
        low = clause.lower()
        zone = self.cfg.match_zone(low) or default_zone
        action = _action(low)

        for key, name in HAZARDS.items():
            if _has_word(key, low):
                return make_detection("hazard", name, zone, action=action, text=clause, confidence=0.95)

        model_hit = next(((m, mk, cat) for pat, (m, mk, cat) in MODELS.items() if re.search(rf"\b{pat}\b", low)), None)
        category = next((cat for word, cat in VEHICLE_CATEGORIES.items() if _has_word(word, low)), None)
        if model_hit or category:
            model, implied_make, implied_cat = model_hit or (None, None, None)
            make = next((name for key, name in MAKES.items() if _has_word(key, low)), None) or implied_make
            color = next((c for c in COLORS if _has_word(c, low)), None)
            attrs = {}
            if "delivery" in low:
                attrs["purpose"] = "delivery"
            if "tinted" in low:
                attrs["tinted_windows"] = True
            if "engine running" in low:
                attrs["engine_running"] = True
            return make_detection("vehicle", category or implied_cat, zone, color=color, make=make, model=model,
                                  action=action, attributes=attrs, text=clause)

        person = next(((noun, role) for word, (noun, role) in PERSON_NOUNS.items() if _has_word(word, low)), None)
        if person:
            noun, role = person
            m = CLOTHING_RE.search(low)
            clothing = m.group(1) if m else None
            attrs = {}
            for item in ("package", "parcel", "bag", "ladder", "torch", "tool"):
                if _has_word(item, low):
                    attrs["carrying"] = item
            if _has_word("lock", low):
                attrs["interest"] = "gate lock"
            elif re.search(r"\bwindows?\b", low):
                attrs["interest"] = "house windows"
            return make_detection("person", "person", zone, clothing=clothing, role=role, action=action,
                                  attributes=attrs, text=clause, noun=noun)

        for animal in ANIMALS:
            if _has_word(animal, low):
                return make_detection("animal", animal, zone, action=action, text=clause, confidence=0.85)

        if re.search(r"\bgate\b.*\bopen\b|\bopen\b.*\bgate\b", low):
            return make_detection("object", "gate_open", zone, text=clause)
        for item in ("package", "parcel", "ladder"):
            if _has_word(item, low):
                return make_detection("object", item, zone, text=clause)
        return None


LLM_SYSTEM_PROMPT = """You are the perception module of a drone security agent watching one private property.
Return ONLY JSON with this shape:
{"description": "<one factual sentence describing the scene>",
 "objects": [{"kind": "vehicle|person|animal|hazard|object",
              "category": "truck|car|suv|van|motorcycle|bus|person|dog|cat|fire|smoke|flood|crash|fallen_tree|explosion|gate_open|package|weapon|knife|...",
              "color": "<main color or null>", "make": "<brand or null>", "model": "<model or null>",
              "clothing": "<for people, e.g. 'black hoodie', else null>",
              "role": "<'security guard' | 'courier' | null>",
              "action": "entering|exiting|parked|stationary|walking|running|climbing|loitering|breaking_in|forcing_entry|tampering|vandalising|stealing|fighting|carrying_weapon|hiding|peering_into_windows|fleeing|falling|lying_on_ground|setting_fire|null (closest word; snake_case)",
              "carrying": "<object a person carries, e.g. 'bag', 'ladder', 'knife', or null>",
              "zone_hint": "<where in the frame/property, e.g. 'gate', 'garage', or null>",
              "confidence": 0.0-1.0}]}
Rules: list only what is visible. Do not guess makes/models unless clearly identifiable.
Hazards are any danger to people or property (fire, smoke, flood, crash, fallen tree, ...): kind "hazard".
Describe what people are doing with the closest action word; do not judge whether it is a threat.
Use null rather than inventing. An empty scene returns "objects": []."""


class LLMPerception:
    """Vision/text LLM perception with JSON output, normalised through make_detection.

    Falls back to the rule-based parser for text frames if the call fails.
    """

    def __init__(self, cfg: PropertyConfig, client, model: str):
        self.cfg, self.client, self.model = cfg, client, model
        self.fallback = RuleBasedPerception(cfg)

    def _call(self, content) -> dict:
        messages = [{"role": "system", "content": LLM_SYSTEM_PROMPT}, {"role": "user", "content": content}]
        try:
            resp = self.client.chat.completions.create(model=self.model, messages=messages, temperature=0,
                                                       response_format={"type": "json_object"})
        except Exception:
            # some OpenAI-compatible providers reject response_format; ask for JSON in the prompt only
            resp = self.client.chat.completions.create(model=self.model, messages=messages, temperature=0)
        text = resp.choices[0].message.content or "{}"
        match = re.search(r"\{.*\}", text, re.S)   # tolerate ```json fences or extra prose
        return json.loads(match.group(0) if match else "{}")

    def _to_detections(self, payload: dict, default_zone: str) -> list[Detection]:
        out = []
        for obj in payload.get("objects", []) or []:
            fallback = default_zone if default_zone in self.cfg.zones else next(iter(self.cfg.zones))
            zone = self.cfg.match_zone(obj.get("zone_hint") or "") or fallback
            out.append(make_detection(
                obj.get("kind", "object"), obj.get("category"), zone, color=obj.get("color"),
                make=obj.get("make"), model=obj.get("model"), clothing=obj.get("clothing"),
                role=obj.get("role"), action=obj.get("action"), confidence=obj.get("confidence", 0.7),
                attributes={"carrying": obj["carrying"].lower()} if isinstance(obj.get("carrying"), str) else None,
                text="", noun=None))
        return out

    def describe_image(self, image_path: str | Path, default_zone: str) -> tuple[str, list[Detection]]:
        b64 = base64.b64encode(Path(image_path).read_bytes()).decode()
        where = (f"Camera is pointed at: {self.cfg.zone_name(default_zone)}." if default_zone in self.cfg.zones else
                 "Camera location is unknown: set zone_hint for each object from what you see "
                 f"(one of: {', '.join(self.cfg.zone_name(z) for z in self.cfg.zones)}).")
        payload = self._call([
            {"type": "text", "text": f"Drone camera frame. {where}"},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ])
        return payload.get("description", ""), self._to_detections(payload, default_zone)

    def perceive(self, frame: Frame) -> list[Detection]:
        try:
            if frame.image_path:
                _, dets = self.describe_image(frame.image_path, frame.telemetry.zone)
                return dets
            payload = self._call(f"Frame description: {frame.description}")
            return self._to_detections(payload, frame.telemetry.zone)
        except Exception:  # network/JSON failure -> deterministic fallback
            return self.fallback.perceive(frame)
