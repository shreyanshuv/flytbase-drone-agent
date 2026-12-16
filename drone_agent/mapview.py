"""Schematic property map (SVG): zones, drone position + trail, objects in view, alert pulses."""
from __future__ import annotations

from html import escape

from .config import PropertyConfig

KIND_COLOR = {"vehicle": "#5b8def", "person": "#e5484d", "animal": "#46a758", "hazard": "#f2994a", "object": "#9a8cd8"}
MODE_COLOR = {"PATROL": "#46a758", "HOLD": "#e2b93b", "TRACK": "#e5484d", "ORBIT": "#f2994a", "RTD": "#9a8cd8"}
OFFSETS = [(0, 0), (-34, 10), (34, 10), (-18, -14), (18, -14)]


def _center(rect):
    x, y, w, h = rect
    return x + w / 2, y + h / 2 + 6


def render_map(cfg: PropertyConfig, drone_zone: str | None, trail_zones: list[str], objects: list[dict],
               alert_zones: set[str], mode: str = "PATROL", height: int = 400) -> str:
    m = cfg.raw["map"]
    W, H = m["width"], m["height"]
    zones = m["zones"]
    out = [f"<svg viewBox='0 0 {W} {H}' width='100%' style='max-height:{height}px;background:#0d1420;"
           f"border:1px solid #1f2a3d;border-radius:12px' xmlns='http://www.w3.org/2000/svg' font-family='Inter,sans-serif'>"]
    out.append("<defs><pattern id='grid' width='20' height='20' patternUnits='userSpaceOnUse'>"
               "<path d='M 20 0 L 0 0 0 20' fill='none' stroke='#141d2c' stroke-width='1'/></pattern></defs>")
    out.append(f"<rect x='0' y='0' width='{W}' height='{H}' fill='url(#grid)'/>")
    out.append(f"<rect x='10' y='8' width='{W - 20}' height='{H - 14}' rx='10' fill='none' stroke='#2b3a55' "
               f"stroke-dasharray='6 5'/>")
    for s in m.get("structures", []):
        x, y, w, h = s["rect"]
        out.append(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='8' fill='#111a29' stroke='#1c273a'/>")
        out.append(f"<text x='{x + w / 2}' y='{y + h / 2 + 4}' fill='#3a4a66' font-size='12' text-anchor='middle'>"
                   f"{escape(s['name'])}</text>")
    for zid, (x, y, w, h) in zones.items():
        hot = zid in alert_zones
        stroke = "#ff5d63" if hot else ("#4f8cff" if zid == drone_zone else "#26344d")
        fill = "rgba(255,93,99,.10)" if hot else ("rgba(79,140,255,.08)" if zid == drone_zone else "#101827")
        out.append(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='8' fill='{fill}' stroke='{stroke}' "
                   f"stroke-width='{2 if hot or zid == drone_zone else 1}'/>")
        out.append(f"<text x='{x + 8}' y='{y + 14}' fill='#7f8aa3' font-size='10' letter-spacing='1'>"
                   f"{escape(cfg.zone_name(zid).upper())}</text>")
        if hot:
            cx, cy = _center((x, y, w, h))
            out.append(f"<circle cx='{cx}' cy='{cy}' r='12' fill='none' stroke='#ff5d63' stroke-width='2'>"
                       "<animate attributeName='r' values='12;46' dur='1.6s' repeatCount='indefinite'/>"
                       "<animate attributeName='opacity' values='.9;0' dur='1.6s' repeatCount='indefinite'/></circle>")

    # objects in view this frame
    per_zone: dict[str, int] = {}
    for o in objects:
        z = o["zone"]
        if z not in zones:
            continue
        i = per_zone.get(z, 0)
        per_zone[z] = i + 1
        cx, cy = _center(zones[z])
        dx, dy = OFFSETS[i % len(OFFSETS)]
        c = KIND_COLOR.get(o["kind"], "#a0a0a0")
        out.append(f"<circle cx='{cx + dx}' cy='{cy + dy}' r='7' fill='{c}' stroke='#0a0e16' stroke-width='2'/>")
        out.append(f"<text x='{cx + dx}' y='{cy + dy + 20}' fill='#d7dbe6' font-size='10' text-anchor='middle'>"
                   f"{escape(o['label'][:22])}</text>")

    # drone trail + drone
    pts = [_center(zones[z]) for z in trail_zones if z in zones]
    if len(pts) > 1:
        path = " ".join(f"{x + 44},{y - 24}" for x, y in pts)
        out.append(f"<polyline points='{path}' fill='none' stroke='#4f8cff' stroke-opacity='.45' "
                   f"stroke-width='1.5' stroke-dasharray='4 4'/>")
    if drone_zone in zones:
        cx, cy = _center(zones[drone_zone])
        mc = MODE_COLOR.get(mode, "#4f8cff")
        # camera footprint on the target zone, aircraft offset above it
        out.append(f"<circle cx='{cx}' cy='{cy}' r='26' fill='{mc}' fill-opacity='.07' stroke='{mc}' "
                   f"stroke-opacity='.4' stroke-dasharray='3 3'/>")
        x, y = cx + 44, cy - 24
        out.append(f"<line x1='{x}' y1='{y}' x2='{cx}' y2='{cy}' stroke='{mc}' stroke-opacity='.35'/>")
        for ax, ay in ((-7, -7), (7, -7), (-7, 7), (7, 7)):
            out.append(f"<circle cx='{x + ax}' cy='{y + ay}' r='4.5' fill='none' stroke='#e6e9f0' stroke-width='1.5'/>")
        out.append(f"<rect x='{x - 4}' y='{y - 4}' width='8' height='8' rx='2' fill='{mc}'/>")
        out.append(f"<text x='{x}' y='{y - 14}' fill='{mc}' font-size='10' font-weight='700' text-anchor='middle'>"
                   f"D-01 · {mode}</text>")
    out.append("</svg>")
    return "".join(out)
