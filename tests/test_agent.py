"""Behaviour tests: run with `python -m pytest -q`."""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from drone_agent.config import PropertyConfig
from drone_agent.models import Frame, Telemetry
from drone_agent.perception import LLMPerception, RuleBasedPerception
from drone_agent.pipeline import SecurityAgent
from drone_agent.qa import QAAgent
from drone_agent.simulator import generate_feed

CFG = PropertyConfig.load()
BASE = datetime(2026, 12, 14, 6, 0)


@pytest.fixture(scope="module")
def day():
    agent = SecurityAgent(CFG)
    agent.run(generate_feed(CFG))
    return agent


def make_frame(n, clock, text, zone="main_gate", day_offset=0, **tel):
    h, m = (int(x) for x in clock.split(":"))
    ts = BASE.replace(hour=h, minute=m) + timedelta(days=day_offset)
    z = CFG.zones[zone]
    telemetry = Telemetry(ts=ts, zone=zone, lat=tel.get("lat", z["lat"]), lon=tel.get("lon", z["lon"]),
                          altitude_m=tel.get("altitude_m", 35), battery_pct=tel.get("battery_pct", 80),
                          wind_mps=tel.get("wind_mps", 3))
    return Frame(frame_id=n, ts=ts, description=text, telemetry=telemetry)


def alerts_by_rule(agent, rule_id):
    return [a for a in agent.alerts if a.rule_id == rule_id]


# ---------- perception ----------
@pytest.mark.parametrize("text,kind,category,label", [
    ("Blue Ford F150 pickup truck entering through main gate", "vehicle", "truck", "Blue Ford F150"),
    ("White delivery van stopped at main gate", "vehicle", "van", "White delivery van"),
    ("Person in black hoodie standing near main gate", "person", "person", "Person in black hoodie"),
    ("Smoke rising near garage", "hazard", "smoke", "Smoke"),
    ("Main gate open, no one present", "object", "gate_open", "Open gate"),
])
def test_parser_examples(text, kind, category, label):
    dets = RuleBasedPerception(CFG).parse(text, "main_gate")
    assert len(dets) == 1
    assert (dets[0].kind, dets[0].category, dets[0].label) == (kind, category, label)


def test_empty_scene_has_no_detections():
    assert RuleBasedPerception(CFG).parse("Main gate clear, no activity", "main_gate") == []


def test_llm_output_is_normalised_like_rules():
    payload = {"description": "A blue pickup truck at the gate.",
               "objects": [{"kind": "vehicle", "category": "pickup", "color": "Blue", "make": "ford",
                            "model": "F-150", "action": "entering", "zone_hint": "gate", "confidence": 0.8}]}
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kw: SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]))))
    frame = make_frame(1, "07:45", "ignored")
    dets = LLMPerception(CFG, fake, "test-model").perceive(frame)
    assert dets[0].label == "Blue Ford F150" and dets[0].category == "truck" and dets[0].zone == "main_gate"


# ---------- logging & memory ----------
def test_truck_logged_correctly(day):
    messages = [log.message for r in day.results for log in r.logs]
    assert "Blue Ford F150 spotted at garage, 12:00 (parked)." in messages


def test_truck_entered_twice(day):
    truck = next(e for e in day.tracker.entities.values() if e.label == "Blue Ford F150")
    assert len(truck.entries) == 2
    assert any("entered twice today" in log.message for r in day.results for log in r.logs)


def test_parked_vehicle_is_one_visit_not_many():
    agent = SecurityAgent(CFG)
    for i, clock in enumerate(["10:00", "10:30", "11:00", "11:30"], start=1):
        agent.ingest(make_frame(i, clock, "Grey Hyundai Creta parked at garage", zone="garage"))
    creta = next(iter(agent.tracker.entities.values()))
    assert len(creta.episodes) == 1
    assert alerts_by_rule(agent, "R6_REPEAT_VISITOR") == []


# ---------- security alerts ----------
def test_loitering_alert_at_midnight(day):
    alerts = alerts_by_rule(day, "R4_LOITERING")
    assert len(alerts) == 1, "one alert per visit, not one per frame"
    a = alerts[0]
    assert a.message.startswith("Person in black hoodie loitering at main gate, 00:01")
    assert a.severity == "critical" and a.ts.strftime("%H:%M") == "00:01"


def test_known_guard_does_not_trigger_loitering(day):
    guard_ids = [e.entity_id for e in day.tracker.entities.values() if e.known_name == "Night guard"]
    assert guard_ids and not [a for a in day.alerts if a.entity_id in guard_ids]


def test_brief_pass_by_is_not_loitering():
    agent = SecurityAgent(CFG)
    agent.ingest(make_frame(1, "23:00", "Man in white shirt walking past main gate"))
    agent.ingest(make_frame(2, "23:04", "Man in white shirt walking past main gate"))
    assert alerts_by_rule(agent, "R4_LOITERING") == []


def test_intrusion_links_back_to_earlier_loitering(day):
    breach = alerts_by_rule(day, "R2_CLIMBING")
    assert len(breach) == 1
    assert "flagged earlier for loitering at main gate, 00:01" in breach[0].message


def test_repeat_unknown_vehicle(day):
    a = alerts_by_rule(day, "R6_REPEAT_VISITOR")
    assert len(a) == 1 and "Red Maruti Swift seen 3 separate times" in a[0].message


def test_unknown_vehicle_at_night(day):
    a = alerts_by_rule(day, "R5_UNKNOWN_VEHICLE_NIGHT")
    assert len(a) == 1 and "Black SUV" in a[0].message and "tinted windows" in a[0].message


def test_daytime_delivery_raises_no_alert(day):
    van = next(e for e in day.tracker.entities.values() if e.label == "White delivery van")
    assert not [a for a in day.alerts if a.entity_id == van.entity_id]


def test_fire_is_critical(day):
    a = alerts_by_rule(day, "R1_HAZARD")
    assert len(a) == 1 and a[0].severity == "critical" and "garage" in a[0].message


def test_gate_open_at_night(day):
    assert len(alerts_by_rule(day, "R7_GATE_OPEN_NIGHT")) == 1


# ---------- safety (telemetry) alerts ----------
def test_low_battery_escalates(day):
    sev = [a.severity for a in alerts_by_rule(day, "S1_BATTERY")]
    assert sev == ["high", "critical"]


def test_altitude_and_wind(day):
    assert len(alerts_by_rule(day, "S2_ALTITUDE")) == 1
    assert len(alerts_by_rule(day, "S3_WIND")) == 1


def test_geofence_breach():
    agent = SecurityAgent(CFG)
    agent.ingest(make_frame(1, "12:00", "Main gate clear, no activity", lat=18.5300, lon=73.8700))
    assert len(alerts_by_rule(agent, "S4_GEOFENCE")) == 1


def test_telemetry_alert_cooldown():
    agent = SecurityAgent(CFG)
    for i, clock in enumerate(["12:00", "12:05", "12:10"], start=1):
        agent.ingest(make_frame(i, clock, "Main gate clear", wind_mps=14))
    assert len(alerts_by_rule(agent, "S3_WIND")) == 1


# ---------- index & queries ----------
def test_query_by_object_truck(day):
    rows = day.index.search("show all truck events")
    assert len(rows) == 7 and all(r["label"] == "Blue Ford F150" for r in rows)


def test_query_by_time_across_midnight(day):
    rows = day.index.frames("23:45", "00:05")
    assert [r["ts"][11:16] for r in rows] == ["23:50", "23:53", "23:56", "00:01", "00:04"]


def test_follow_up_question_offline(day):
    qa = QAAgent(day.index, CFG.name)
    answer, trace = qa.ask("How many times did the blue truck enter?")
    assert "entered 2 time(s)" in answer and trace[0]["tool"] == "entity_history"
    answer, _ = qa.ask("What objects were in the video?")
    assert "Red Maruti Swift" in answer and "Person in black hoodie" in answer


# ---------- reasoning: threat, incidents, actions ----------
def test_threat_ranks_intruder_highest_with_evidence(day):
    profiles = sorted(day.threat.profiles.values(), key=lambda p: -p.score)
    top = profiles[0]
    assert top.label == "Person in black hoodie" and top.score == 100 and top.level == "critical"
    reasons = " | ".join(e.reason for e in top.evidence)
    assert "inspecting gate lock" in reasons and "climbing at north perimeter" in reasons


def test_known_entities_score_zero(day):
    assert all(p.score == 0 for p in day.threat.profiles.values() if p.known)


def test_risk_builds_over_time(day):
    hoodie = next(p for p in day.threat.profiles.values() if p.label == "Person in black hoodie")
    t = lambda clock, d=1: BASE.replace(hour=int(clock[:2]), minute=int(clock[3:])) + timedelta(days=d)  # noqa: E731
    assert hoodie.score_at(BASE.replace(hour=23, minute=50)) < hoodie.score_at(t("00:01")) < hoodie.score_at(t("01:32"))


def test_alerts_fused_into_incidents(day):
    incidents = day.incidents()
    assert len(incidents) < len(day.alerts)
    first = incidents[0]
    assert first.title == "Intrusion: Person in black hoodie" and len(first.alerts) == 4
    assert first.alerts[0].rule_id == "R8_STRANGER_NIGHT" and first.alerts[0].ts.strftime("%H:%M") == "23:50", \
        "flagged the moment a stranger appears at night, before it becomes loitering"
    assert "inspecting gate lock" in first.narrative


def test_autonomy_policy(day):
    acts = {(a.alert_rule, a.name): a for a in day.planner.actions}
    assert acts[("R4_LOITERING", "Hold & observe")].status == "executed"
    assert acts[("R4_LOITERING", "Speaker talk-down")].status == "pending"
    assert acts[("R2_CLIMBING", "Call police (112)")].escalation
    assert acts[("S1_BATTERY", "Return to dock")].autonomy == "auto"


def test_flight_safety_overrides_tracking():
    agent = SecurityAgent(CFG)
    agent.ingest(make_frame(1, "01:30", "Person in black hoodie climbing north perimeter fence",
                            zone="perimeter_north", day_offset=1, battery_pct=12))
    track = next(a for a in agent.planner.actions if a.name == "Track intruder")
    assert track.status == "overridden"
    assert agent.planner.mode_at(track.ts)[0] == "RTD"


def test_human_approval_flow(day):
    pending = next(a for a in day.planner.actions if a.status == "pending")
    day.planner.decide(pending.action_id, approve=True)
    assert pending.status == "approved"


# ---------- drone-agnostic ingestion ----------
from drone_agent.adapters import parse_dji_srt, parse_flight_csv, frames_from_observations  # noqa: E402
from drone_agent.simulator import load_legacy_demo  # noqa: E402

SRT_NEW = """1
00:00:00,000 --> 00:00:00,033
<font size="28">FrameCnt: 1, DiffTime: 33ms
2026-12-14 22:05:00.123
[iso: 100] [latitude: 18.521000] [longitude: 73.857600] [rel_alt: 30.500 abs_alt: 590.5] </font>

2
00:00:01,000 --> 00:00:01,033
<font size="28">FrameCnt: 31, DiffTime: 33ms
2026-12-14 22:05:01.123
[iso: 100] [latitude: 18.521300] [longitude: 73.857200] [rel_alt: 31.000 abs_alt: 591.0] </font>
"""
SRT_OLD = """1
00:00:00,000 --> 00:00:01,000
HOME(73.8569,18.5208) 2017.08.11 22:05:00
GPS(73.857600,18.521000,590) BAROMETER:29.8
"""


def test_parse_dji_srt_new_format():
    track = parse_dji_srt(SRT_NEW)
    assert len(track) == 2
    p = track.at(0.9)
    assert (p.lat, p.lon, p.altitude_m) == (18.5213, 73.8572, 31.0)
    assert track.capabilities() == {"timestamps": True, "gps": True, "altitude": True, "battery": False}


def test_parse_dji_srt_old_format():
    p = parse_dji_srt(SRT_OLD).at(0)
    assert (p.lat, p.lon, p.altitude_m) == (18.521, 73.8576, 29.8)


def test_parse_flight_csv_with_battery():
    track = parse_flight_csv("time(millisecond),latitude,longitude,height(m),battery(%)\n"
                             "0,18.5204,73.8567,30,80\n5000,18.5207,73.8573,32,79\n")
    p = track.at(5)
    assert p.t == 5 and p.battery_pct == 79 and p.altitude_m == 32


def test_gps_resolves_zone():
    assert CFG.zone_for(18.5210, 73.8576) == "backyard"
    assert CFG.zone_for(None, None) is None


def test_video_only_source_runs_without_telemetry():
    frames = frames_from_observations(
        [{"t": t, "description": "Person in red jacket standing near garage"} for t in (0, 300, 660)],
        CFG, track=None, start=BASE.replace(hour=23), source="video_only")
    agent = SecurityAgent(CFG)
    agent.run(frames)
    assert frames[0].telemetry.battery_pct is None and frames[0].telemetry.zone == "garage"
    assert not [a for a in agent.alerts if a.category == "safety"], "no telemetry -> no safety rules, no crash"
    assert alerts_by_rule(agent, "R4_LOITERING")


def test_legacy_drone_demo_end_to_end():
    agent = SecurityAgent(CFG)
    agent.run(load_legacy_demo(CFG))
    rules = {a.rule_id for a in agent.alerts}
    assert {"R3_NIGHT_RESTRICTED", "R4_LOITERING", "R2_CLIMBING", "S2_ALTITUDE"} <= rules
    assert "S1_BATTERY" not in rules        # the legacy drone does not report battery
    assert agent.incidents()[0].title == "Intrusion: Man in dark jacket"


def test_merge_feeds_orders_clips_into_one_night():
    from scripts.merge_feeds import merge_feeds
    fire = frames_from_observations([{"t": t, "description": "Flames and smoke in the backyard"} for t in (0, 20)],
                                    CFG, track=None, start=BASE.replace(hour=1), source="video_only")
    lot = frames_from_observations([{"t": t, "description": "Unknown van parked on the driveway"} for t in (0, 20)],
                                   CFG, track=None, start=BASE.replace(hour=0), source="video_only")
    merged = merge_feeds([fire, lot])
    assert [f.frame_id for f in merged] == [1, 2, 3, 4]
    assert [f.ts for f in merged] == sorted(f.ts for f in merged)
    assert merged[0].telemetry.zone == "driveway" and merged[-1].telemetry.zone == "backyard"
    assert fire[0].frame_id == 1 and lot[0].frame_id == 1, "inputs are not mutated"


FIRE_CLIP = Path(__file__).resolve().parents[1] / "data" / "clips" / "fire.mp4"


@pytest.mark.skipif(not FIRE_CLIP.exists(), reason="sample clip not present")
def test_upload_without_key_still_reports_fire(tmp_path):
    from ui.footage import _analyse
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(FIRE_CLIP.read_bytes())
    res = _analyse(clip, "backyard", BASE.replace(hour=1), CFG, None, "unused")
    assert res["kept"] >= 2 and res["sampled"] > res["kept"], "scene-change filter drops frames"
    assert "offline" in res["used"], "no key -> offline scan"
    assert {a["rule_id"] for a in res["agent"].index.alerts()} == {"R1_HAZARD"}
    assert "Call fire services (101)" in res["report"] and "WAITING FOR A HUMAN" in res["report"]


@pytest.mark.skipif(not FIRE_CLIP.exists(), reason="sample clip not present")
def test_upload_with_vision_model_raises_fire_alert(tmp_path):
    from ui.footage import _analyse
    payload = {"description": "Flames in the backyard", "objects": [{"kind": "hazard", "category": "fire",
                                                                     "zone_hint": "backyard", "confidence": 0.9}]}
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kw: SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]))))
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(FIRE_CLIP.read_bytes())
    res = _analyse(clip, "backyard", BASE.replace(hour=1), CFG, fake, "fake-vision")
    assert res["kept"] <= 12, "upload never sends more than the AI cap"
    assert {a["rule_id"] for a in res["agent"].index.alerts()} == {"R1_HAZARD"}


REAL_FRAMES = Path(__file__).resolve().parents[1] / "data" / "real_frames"


@pytest.mark.skipif(not REAL_FRAMES.exists(), reason="real keyframes not present")
def test_offline_vision_finds_fire_without_false_alarms_on_parking_lot():
    from drone_agent.cv_perception import OfflineVision
    ov = OfflineVision(CFG)
    fire = [ov.describe_image(p, "backyard")[1] for p in sorted((REAL_FRAMES / "fire").glob("*.jpg"))]
    lot = [ov.describe_image(p, "driveway")[1] for p in sorted((REAL_FRAMES / "parking").glob("*.jpg"))]
    assert all(d and d[0].kind == "hazard" for d in fire), "every fire keyframe flagged"
    assert not any(lot), "street lights are not fire"


INTRUDER_CLIP = Path(__file__).resolve().parents[1] / "data" / "test_clips" / "intruder_ai_generated.mp4"


@pytest.mark.skipif(not INTRUDER_CLIP.exists(), reason="test clip not present")
def test_upload_without_key_catches_night_intruder_and_lamp_is_not_fire(tmp_path):
    """AI-generated test clip: a hooded figure walks past a lit gate at night. The lamp must not read as fire."""
    from ui.footage import _analyse
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(INTRUDER_CLIP.read_bytes())
    res = _analyse(clip, "perimeter_north", BASE.replace(hour=23, minute=50), CFG, None, "unused")
    rules = {a["rule_id"] for a in res["agent"].index.alerts()}
    assert "R1_HAZARD" not in rules, "a garden lamp is not a fire"
    assert "R3_NIGHT_RESTRICTED" in rules, "moving figure on the perimeter at night -> intrusion"


@pytest.mark.skipif(not FIRE_CLIP.exists(), reason="sample clip not present")
def test_offline_fire_scan_needs_darkness():
    import cv2
    from drone_agent.cv_perception import is_fire
    cap = cv2.VideoCapture(str(FIRE_CLIP))
    ok, frame = cap.read()
    cap.release()
    assert ok and is_fire(frame)[0], "night fire frame is fire"
    assert not is_fire(cv2.convertScaleAbs(frame, alpha=1.0, beta=120))[0], "same colours in daylight: no guess"


def test_real_clips_have_incident_reports():
    import json as _json
    from drone_agent.report import build_report
    from drone_agent.simulator import load_feed
    index = _json.loads((Path(__file__).resolve().parents[1] / "data" / "clips" / "index.json").read_text(encoding="utf-8"))
    for clip in index:
        agent = SecurityAgent(CFG)
        agent.run(load_feed(Path(__file__).resolve().parents[1] / clip["feed"]))
        assert agent.incidents(), f"{clip['name']} produces incidents"
        assert build_report(agent, clip["title"], "real clip").count("### ") == len(agent.incidents())


def test_incident_report_lists_actions_and_pending_decisions(day):
    from drone_agent.report import build_report
    text = build_report(day, "Test day", "simulated feed")
    assert text.startswith("# Incident report: Test day")
    assert "WAITING FOR A HUMAN" in text and "Call police (112)" in text
    assert text.count("### ") == len(day.incidents())


def test_timeline_repeats_are_collapsed():
    from drone_agent.report import compress_timeline
    t = BASE.replace(hour=1)
    steps = compress_timeline([(t, "fire at backyard"), (t + timedelta(seconds=20), "fire at backyard"),
                               (t + timedelta(seconds=40), "ALERT fire / smoke"), (t + timedelta(seconds=60), "fire at backyard")])
    assert [(s[2], s[3]) for s in steps] == [("fire at backyard", 2), ("ALERT fire / smoke", 1), ("fire at backyard", 1)]


# ---------- API key rotation (fake clients, no network) ----------

class _ApiError(Exception):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


def _fake_client(behaviour, calls):
    """behaviour: model -> status code to fail with, or None to succeed."""
    def create(**kw):
        calls.append(kw["model"])
        code = behaviour.get(kw["model"])
        if code:
            raise _ApiError(code)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


@pytest.fixture
def rotation():
    from drone_agent import llm
    llm._cooldown.clear()
    llm._dead.clear()
    yield llm
    llm._cooldown.clear()
    llm._dead.clear()


def test_quota_error_switches_to_next_key_and_parks_the_used_one(rotation):
    calls = {"k1": [], "k2": []}
    plan = {"k1": {"m": 429}, "k2": {}}
    client = rotation.RotatingClient(["k1", "k2"], lambda k: _fake_client(plan[k], calls[k]))
    assert client.chat.completions.create(model="m", messages=[]).choices[0].message.content == "ok"
    assert client.last_used == (1, "m")
    client.chat.completions.create(model="m", messages=[])
    assert len(calls["k1"]) == 1 and len(calls["k2"]) == 2, "an exhausted key is skipped, not retried every call"


def test_bad_key_is_dropped_and_other_errors_are_not_swallowed(rotation):
    calls = {"k1": [], "k2": []}
    plan = {"k1": {"m": 401}, "k2": {"m": 500}}
    client = rotation.RotatingClient(["k1", "k2"], lambda k: _fake_client(plan[k], calls[k]))
    with pytest.raises(_ApiError):
        client.chat.completions.create(model="m", messages=[])
    assert 0 in rotation._dead and 1 not in rotation._dead, "500 is not the key's fault"


def test_every_key_out_of_quota_falls_back_to_next_model(rotation):
    calls = {"k1": [], "k2": []}
    plan = {"k1": {"preview": 429}, "k2": {"preview": 429}}
    client = rotation.RotatingClient(["k1", "k2"], lambda k: _fake_client(plan[k], calls[k]), ["lite"])
    client.chat.completions.create(model="preview", messages=[])
    assert client.last_used == (0, "lite")


def test_keys_read_from_numbered_and_list_secrets(rotation, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "a")
    monkeypatch.setenv("LLM_API_KEY_2", "b")
    monkeypatch.setenv("LLM_API_KEYS", "c, a")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert rotation.api_keys() == ["c", "a", "b"], "all keys, duplicates removed"


def test_report_says_who_wrote_the_summary(day):
    from drone_agent.qa import summarize_ex
    from drone_agent.report import build_report
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kw: SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="AI line."))]))))
    text, by = summarize_ex(day.index, fake, "fake-model")
    assert text == "AI line." and by.startswith("AI")
    assert summarize_ex(day.index)[1].startswith("fixed template")
    assert "Summary written by: AI" in build_report(day, "t", "s", summary=(text, by))


def test_chatbot_handles_greetings_and_unknown_questions(day):
    from drone_agent.qa import QAAgent
    qa = QAAgent(day.index, CFG.name, agent=day)
    hello, _ = qa.ask("hi")
    assert hello.startswith("Hi!") and "Try:" in hello
    miss, _ = qa.ask("zebra crossing the moon")
    assert "won't guess" in miss and "Try:" in miss


def test_stranger_at_any_zone_at_night_is_flagged_but_known_guard_is_not(day):
    strangers = [a for a in day.alerts if a.rule_id == "R8_STRANGER_NIGHT"]
    assert [a.ts.strftime("%H:%M") for a in strangers] == ["23:50"]
    assert all("guard" not in a.message.lower() for a in strangers)


@pytest.mark.skipif(not INTRUDER_CLIP.exists(), reason="test clip not present")
def test_upload_at_main_gate_flags_the_stranger(tmp_path):
    from ui.footage import _analyse
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(INTRUDER_CLIP.read_bytes())
    res = _analyse(clip, "main_gate", BASE.replace(hour=23, minute=50), CFG, None, "unused")
    assert {a["rule_id"] for a in res["agent"].index.alerts()} == {"R8_STRANGER_NIGHT"}


def test_one_person_described_three_ways_in_a_clip_is_one_incident():
    """A vision model called one walker 'black jacket', 'black hoodie', 'black hooded jacket' within seconds."""
    from drone_agent.adapters import frames_from_observations
    from drone_agent.perception import make_detection
    looks = [("main_gate", "black jacket and dark pants", "walking"), ("main_gate", "black hoodie", "standing"),
             ("perimeter_north", "black hooded jacket", "climbing")]
    obs = [{"t": 2.0 * n, "description": c, "image_path": None,
            "detections": [make_detection("person", None, z, clothing=c, action=a)]} for n, (z, c, a) in enumerate(looks)]
    frames = frames_from_observations(obs, CFG, track=None, start=BASE.replace(hour=23, minute=50), source="upload",
                                      default_zone="main_gate")
    agent = SecurityAgent(CFG)
    agent.run(frames)
    assert len([e for e in agent.tracker.entities.values() if e.kind == "person"]) == 1
    assert len(agent.incidents()) == 1


def test_two_strangers_in_different_colours_stay_two():
    from drone_agent.adapters import frames_from_observations
    from drone_agent.perception import make_detection
    obs = [{"t": 0.0, "description": "a", "image_path": None,
            "detections": [make_detection("person", None, "main_gate", clothing="red saree")]},
           {"t": 3.0, "description": "b", "image_path": None,
            "detections": [make_detection("person", None, "main_gate", clothing="black hoodie")]}]
    frames = frames_from_observations(obs, CFG, track=None, start=BASE.replace(hour=23, minute=50), source="upload",
                                      default_zone="main_gate")
    agent = SecurityAgent(CFG)
    agent.run(frames)
    assert len([e for e in agent.tracker.entities.values() if e.kind == "person"]) == 2


def test_similar_incidents_in_one_clip_are_grouped():
    from drone_agent.simulator import load_feed
    root = Path(__file__).resolve().parents[1] / "data"
    fire = SecurityAgent(CFG)
    fire.run(load_feed(root / "clip_fire.json"))
    assert [i.title for i in fire.incidents()] == ["Fire / smoke: Fire at backyard and Smoke at backyard"]
    lot = SecurityAgent(CFG)
    lot.run(load_feed(root / "clip_parking.json"))
    titles = [i.title for i in lot.incidents()]
    assert "Suspicious vehicle: 5 unknown vehicles" in titles and len(titles) == 2
    grouped = next(i for i in lot.incidents() if i.title.startswith("Suspicious vehicle"))
    from drone_agent.report import incident_actions
    assert len(incident_actions(lot, grouped)) == 2 * 5, "each car keeps its own orbit + notify"


# ---------- generality: situations none of the sample clips contain ----------

def _fake_vision(payload):
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kw: SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]))))


def _run_described(objects, hour, zone="auto", n=3):
    from drone_agent.adapters import frames_from_observations
    from drone_agent.perception import LLMPerception
    vision = LLMPerception(CFG, _fake_vision({"description": "scene", "objects": objects}), "fake")
    img = sorted((REAL_FRAMES / "parking").glob("*.jpg"))[0]
    obs = []
    for k in range(n):
        desc, dets = vision.describe_image(img, zone)
        obs.append({"t": 2.0 * k, "description": desc, "image_path": None, "detections": dets})
    frames = frames_from_observations(obs, CFG, track=None, start=BASE.replace(hour=hour, minute=0), source="upload",
                                      default_zone="main_gate")
    agent = SecurityAgent(CFG)
    agent.run(frames)
    return agent


@pytest.mark.skipif(not REAL_FRAMES.exists(), reason="real keyframes not present")
def test_daytime_break_in_is_critical_even_outside_night_hours():
    agent = _run_described([{"kind": "person", "clothing": "red t-shirt", "action": "Breaking in",
                             "zone_hint": "front door"}], hour=14)
    alerts = [a for a in agent.alerts if a.rule_id == "R9_SUSPICIOUS_ACTIVITY"]
    assert len(alerts) == 1 and alerts[0].severity == "critical", "raised once, not on every frame"
    assert alerts[0].zone == "main_gate", "'front door' read from the scene maps to a property zone"
    assert len(agent.incidents()) == 1


@pytest.mark.skipif(not REAL_FRAMES.exists(), reason="real keyframes not present")
def test_person_carrying_a_knife_is_flagged():
    agent = _run_described([{"kind": "person", "clothing": "grey hoodie", "action": "walking", "carrying": "Knife",
                             "zone_hint": "garden"}], hour=16, n=1)
    assert [(a.rule_id, a.severity, a.zone) for a in agent.alerts] == [("R9_SUSPICIOUS_ACTIVITY", "critical", "backyard")]


@pytest.mark.skipif(not REAL_FRAMES.exists(), reason="real keyframes not present")
def test_any_hazard_the_model_names_is_a_hazard_alert():
    agent = _run_described([{"kind": "hazard", "category": "flood", "zone_hint": "parking lot"}], hour=10, n=1)
    assert [a.rule_id for a in agent.alerts] == ["R1_HAZARD"] and agent.alerts[0].zone == "driveway"
    inc = agent.incidents()[0]
    assert inc.title.startswith("Flood:"), "a flood is not headed 'Fire / smoke'"
    names = [a.name for a in agent.planner.actions]
    assert "Call emergency services (112)" in names and not any("fire" in n.lower() for n in names)
    assert "fire" not in agent.alerts[0].recommendation.lower()
    other = _run_described([{"kind": "hazard", "category": "fallen tree", "zone_hint": "garden"}], hour=10, n=1)
    assert other.incidents()[0].title.startswith("Hazard:"), "unknown hazard types get a generic heading"


@pytest.mark.skipif(not REAL_FRAMES.exists(), reason="real keyframes not present")
def test_ordinary_daytime_walker_raises_nothing():
    agent = _run_described([{"kind": "person", "clothing": "blue shirt", "action": "walking", "zone_hint": "street"}],
                           hour=11)
    assert agent.alerts == [], "no rule fires for normal behaviour in daylight"


def test_behaviour_words_come_from_config_not_code():
    assert CFG.behaviour_severity["breaking_in"] == "critical" and CFG.behaviour_severity["vandalising"] == "high"
    assert "knife" in CFG.dangerous_objects


@pytest.mark.skipif(not INTRUDER_CLIP.exists(), reason="test clip not present")
def test_night_is_guessed_from_dark_footage():
    from drone_agent.cv_perception import clip_is_dark
    assert clip_is_dark(INTRUDER_CLIP)


def test_incident_report_downloads_as_pdf():
    from drone_agent.report import build_report
    from drone_agent.report_pdf import report_file
    agent = SecurityAgent(CFG)
    agent.run(generate_feed(CFG))
    odd = ("AI text with “quotes” – dashes → arrows, __under__ --dash-- ~~x~~ and ✅ 日本", "AI (test)")
    data, name, mime = report_file(build_report(agent, "Day", "Day", summary=odd), "incident_report_day")
    assert name.endswith(".pdf") and mime == "application/pdf"
    assert data.startswith(b"%PDF") and data.rstrip().endswith(b"%%EOF")
    assert data.count(b"/Type /Page\n") + data.count(b"/Type /Page ") >= 2, "7 incidents need more than one page"


def test_action_history_lists_every_action_with_why_and_incident(day):
    from drone_agent.history import action_history
    rows = action_history(day)
    assert len(rows) == len(day.planner.actions) > 0
    assert rows[0]["time"] >= rows[-1]["time"] or rows[0]["id"] > rows[-1]["id"]   # newest first
    assert all(r["why"] for r in rows)
    assert any(r["who"] == "Needs a person" and r["outcome"] == "Waiting for you" for r in rows)
    assert sum(1 for r in rows if r["incident"]) >= len(rows) // 2


def test_human_decision_is_recorded_in_history():
    from drone_agent.history import action_history
    agent = SecurityAgent(CFG)
    agent.run(generate_feed(CFG))
    todo = next(a for a in agent.planner.actions if a.status == "pending")
    agent.planner.decide(todo.action_id, True)
    row = next(r for r in action_history(agent) if r["id"] == todo.action_id)
    assert row["outcome"] == "Approved by you" and row["decided_at"]


def test_live_map_player_carries_alert_and_action_logs():
    from ui.player import player_html
    html = player_html(CFG, [{"t": "x", "zone": "main_gate", "trail": [], "objects": [], "hot": [], "mode": "PATROL",
                              "mc": "#fff", "side": "", "alert": None}],
                       alerts=[{"n": 0, "t": "23:50", "sev": "high", "color": "#f00", "title": "Stranger", "message": "m"}],
                       actions=[{"n": 0, "t": "23:50", "name": "Track person", "who": "AUTO", "color": "#0f0",
                                 "status": "Done", "why": "Stranger at Main gate"}])
    assert "Alerts so far" in html and "Actions so far" in html and "Track person" in html
