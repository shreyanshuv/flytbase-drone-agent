"""Smooth map replay that runs in the browser.

The old replay re-ran Python and redrew the whole SVG for every snapshot, so it stuttered.
Here Python sends every snapshot once as JSON; the browser plays them, and the drone glides
between zones with a CSS transition. No reruns while playing.
"""
from __future__ import annotations

import json
from html import escape

from drone_agent.config import PropertyConfig
from drone_agent.mapview import KIND_COLOR

from .style import BASE_CSS

DRONE_OFFSET = (44, -24)   # aircraft drawn up-right of the zone it is looking at


def _center(rect) -> tuple[float, float]:
    x, y, w, h = rect
    return x + w / 2, y + h / 2 + 6


def base_map_svg(cfg: PropertyConfig) -> str:
    """Static layer: grid, fence, buildings, zones. Dynamic layers are filled in by the browser."""
    m = cfg.raw["map"]
    W, H = m["width"], m["height"]
    out = [f"<svg id='map' viewBox='0 0 {W} {H}' xmlns='http://www.w3.org/2000/svg'>",
           "<defs><pattern id='grid' width='20' height='20' patternUnits='userSpaceOnUse'>"
           "<circle cx='1' cy='1' r='.8' fill='#262626'/></pattern></defs>",
           f"<rect width='{W}' height='{H}' fill='url(#grid)'/>",
           f"<rect x='10' y='8' width='{W - 20}' height='{H - 14}' fill='none' stroke='#333' stroke-dasharray='6 5'/>"]
    for s in m.get("structures", []):
        x, y, w, h = s["rect"]
        out.append(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' fill='#1c1c1c' stroke='#2a2a2a'/>"
                   f"<text x='{x + w / 2}' y='{y + h / 2 + 4}' class='struct'>{escape(s['name'])}</text>")
    for zid, (x, y, w, h) in m["zones"].items():
        out.append(f"<rect id='z-{escape(zid)}' class='zone' x='{x}' y='{y}' width='{w}' height='{h}'/>"
                   f"<text x='{x + 8}' y='{y + 15}' class='zlabel'>{escape(cfg.zone_name(zid).upper())}</text>")
    dx, dy = DRONE_OFFSET
    out.append("<g id='objects'></g><polyline id='trail' points='' />"
               "<g id='foot'><circle r='26' class='footprint'/></g>"
               f"<g id='drone'><line x1='0' y1='0' x2='{-dx}' y2='{-dy}' class='tether'/>"
               + "".join(f"<circle cx='{ax}' cy='{ay}' r='4.5' class='rotor'/>" for ax, ay in ((-7, -7), (7, -7), (-7, 7), (7, 7)))
               + "<rect x='-4' y='-4' width='8' height='8' class='body'/>"
               "<text id='dlabel' y='-15' class='dlabel'>D-01</text></g></svg>")
    return "".join(out)


def player_html(cfg: PropertyConfig, snapshots: list[dict], start_index: int = 0, height: int = 560,
                alerts: list[dict] | None = None, actions: list[dict] | None = None) -> str:
    """snapshots: [{t, zone, trail, objects:[{kind,label,zone}], hot:[zone], mode, mc, side, alert|None}]
    alerts:  [{n, t, sev, color, title, message}]   n = snapshot index the alert was raised on
    actions: [{n, t, name, who, color, status, why}] the logs under the map show everything up to the current snapshot
    """
    zones = cfg.raw["map"]["zones"]
    centers = {z: _center(r) for z, r in zones.items()}
    data = json.dumps({"frames": snapshots, "centers": centers, "kindColor": KIND_COLOR,
                       "offset": DRONE_OFFSET, "start": start_index,
                       "alerts": alerts or [], "actions": actions or []})
    return f"""<!DOCTYPE html><html><head><meta charset='utf-8'><style>{BASE_CSS}
body {{margin:0; background:transparent; color:var(--text); font-family:'Geist',sans-serif;}}
.wrap {{display:grid; grid-template-columns:1.35fr 1fr; gap:1rem; align-items:start;}}
.left {{display:flex; flex-direction:column; min-width:0;}}
.ctrl {{display:flex; align-items:center; gap:.6rem; margin-bottom:.6rem; font-family:var(--mono); font-size:.72rem;}}
.ctrl button {{background:var(--accent); color:#fff; border:0; padding:.45rem .9rem; font-family:var(--mono);
  font-size:.72rem; letter-spacing:.1em; text-transform:uppercase; cursor:pointer; min-width:84px;}}
.ctrl select {{background:var(--panel); color:var(--text); border:1px solid var(--line); padding:.35rem; font-family:var(--mono);}}
.ctrl input[type=range] {{flex:1; accent-color:var(--accent);}}
.ctrl .clock {{color:var(--strong); min-width:150px; text-align:right;}}
#map {{width:100%; height:auto; display:block; background:#161616; border:1px solid var(--line);}}
.zone {{fill:#181818; stroke:#2e2e2e; stroke-width:1; transition:fill .5s, stroke .5s;}}
.zone.cam {{fill:rgba(217,91,40,.07); stroke:var(--accent); stroke-width:1.5;}}
.zone.hot {{fill:rgba(229,72,77,.10); stroke:#e5484d; stroke-width:1.5;}}
.zlabel {{fill:#777; font:600 9px var(--mono); letter-spacing:1px;}}
.struct {{fill:#444; font:11px 'Geist',sans-serif; text-anchor:middle;}}
.footprint {{fill:var(--mc,#d95b28); fill-opacity:.08; stroke:var(--mc,#d95b28); stroke-opacity:.5; stroke-dasharray:3 3;}}
.tether {{stroke:var(--mc,#d95b28); stroke-opacity:.35;}}
.rotor {{fill:none; stroke:#e6e6e6; stroke-width:1.4;}}
.body {{fill:var(--mc,#d95b28);}}
.dlabel {{fill:var(--mc,#d95b28); font:600 9px var(--mono); letter-spacing:1px; text-anchor:middle;}}
#trail {{fill:none; stroke:var(--accent); stroke-opacity:.35; stroke-width:1.2; stroke-dasharray:3 4;}}
.obj {{animation:fadein .45s ease;}} .obj text {{fill:#cfcfcf; font:10px 'Geist',sans-serif; text-anchor:middle;}}
.pulse {{fill:none; stroke:#e5484d; stroke-width:1.5;}}
@keyframes fadein {{from {{opacity:0}} to {{opacity:1}}}}
.legend {{font-family:var(--mono); font-size:.66rem; color:var(--muted); margin-top:.45rem; letter-spacing:.04em;}}
.legend i {{display:inline-block; width:7px; height:7px; margin:0 5px 0 10px;}}
.side {{max-height:{height}px; overflow-y:auto; padding-right:.4rem;}}
.flash {{position:absolute; left:12px; top:12px; right:12px; padding:.55rem .8rem; background:#1a1a1a;
  border-left:3px solid var(--c); font-size:.84rem; color:var(--strong); opacity:0; transition:opacity .4s; pointer-events:none;}}
.flash.on {{opacity:1;}}
.mapbox {{position:relative;}}
.ticks {{position:relative; height:18px; margin-top:.55rem; background:var(--panel); border:1px solid var(--line);}}
.ticks .tk {{position:absolute; top:3px; width:3px; height:10px; background:var(--c); cursor:pointer; transform:translateX(-1px);}}
.ticks .tk:hover {{height:12px; top:2px;}}
.ticks .now {{position:absolute; top:-3px; bottom:-3px; width:2px; background:var(--strong); pointer-events:none;}}
.tabs {{display:flex; gap:.3rem; margin-top:.7rem;}}
.tabs button {{background:var(--panel); color:var(--muted); border:1px solid var(--line); padding:.3rem .7rem;
  font-family:var(--mono); font-size:.68rem; letter-spacing:.08em; text-transform:uppercase; cursor:pointer;}}
.tabs button.on {{color:var(--strong); border-color:var(--accent);}}
.log {{max-height:190px; overflow-y:auto; border:1px solid var(--line); border-top:0; background:var(--panel);}}
.log .row {{display:grid; grid-template-columns:70px 1fr; gap:.5rem; padding:.35rem .6rem; border-left:2px solid var(--c);
  border-bottom:1px solid var(--line); cursor:pointer; font-size:.8rem;}}
.log .row:hover {{background:var(--panel2);}}
.log .row.cur {{background:rgba(217,91,40,.10);}}
.log .row .w {{font-family:var(--mono); font-size:.7rem; color:var(--muted);}}
.log .row b {{color:var(--strong); font-weight:600;}}
.log .row .x {{color:var(--muted); font-size:.75rem;}}
.log .empty {{padding:.6rem; color:var(--muted); font-size:.8rem;}}
</style></head><body>
<div class='wrap'><div class='left'>
  <div class='ctrl'><button id='play'>▶ Play</button>
    <select id='speed'><option value='1400'>1x</option><option value='700' selected>2x</option><option value='350'>4x</option></select>
    <input id='pos' type='range' min='0' value='0'><span class='clock' id='clock'></span></div>
  <div class='mapbox'>{base_map_svg(cfg)}<div class='flash' id='flash'></div></div>
  <div class='legend'>{''.join(f"<i style='background:{c}'></i>{k}" for k, c in KIND_COLOR.items())}
    &nbsp;· red outline = active alert · dashed = drone path</div>
  <div class='ticks' id='ticks' title='Alerts on the timeline: click one to jump there'></div>
  <div class='tabs'><button id='tab-a' class='on'></button><button id='tab-c'></button></div>
  <div class='log' id='log'></div>
</div><div class='side' id='side'></div></div>
<script>
const D = {data};
const F = D.frames, C = D.centers, [OX, OY] = D.offset;
const $ = id => document.getElementById(id);
const pos = $('pos'), play = $('play'), speed = $('speed');
pos.max = F.length - 1;
let i = Math.min(D.start, F.length - 1), timer = null, flashT = null, tween = null, cur = null;
function place(x, y) {{
  cur = [x, y];
  $('foot').setAttribute('transform', `translate(${{x}},${{y}})`);
  $('drone').setAttribute('transform', `translate(${{x + OX}},${{y + OY}})`);
}}
function glide(tx, ty, dur) {{   // timer-driven ease-in-out: smooth without relying on CSS transitions
  clearInterval(tween);
  if (!cur || dur <= 0) return place(tx, ty);
  const [sx, sy] = cur, t0 = performance.now();
  tween = setInterval(() => {{
    const k = Math.min(1, (performance.now() - t0) / (dur * 1000));
    const e = k < .5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
    place(sx + (tx - sx) * e, sy + (ty - sy) * e);
    if (k >= 1) clearInterval(tween);
  }}, 16);
}}
const esc = s => String(s).replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
function draw(n, animate) {{
  const f = F[n], dur = animate ? Math.min(0.85, speed.value / 1000 * 0.8) : 0;
  document.documentElement.style.setProperty('--mc', f.mc);
  document.querySelectorAll('.zone').forEach(z => {{
    const id = z.id.slice(2); z.classList.toggle('hot', f.hot.includes(id)); z.classList.toggle('cam', id === f.zone);
  }});
  if (C[f.zone]) {{
    const [cx, cy] = C[f.zone];
    glide(cx, cy, dur);
  }}
  $('dlabel').textContent = 'D-01 · ' + f.mode;
  $('trail').setAttribute('points', f.trail.filter(z => C[z]).map(z => (C[z][0] + OX) + ',' + (C[z][1] + OY)).join(' '));
  const per = {{}}, offs = [[0,0],[-34,10],[34,10],[-18,-14],[18,-14]];
  let html = f.hot.filter(z => C[z]).map(z => `<circle class='pulse' cx='${{C[z][0]}}' cy='${{C[z][1]}}' r='12'>
     <animate attributeName='r' values='12;46' dur='1.6s' repeatCount='indefinite'/>
     <animate attributeName='opacity' values='.9;0' dur='1.6s' repeatCount='indefinite'/></circle>`).join('');
  f.objects.forEach(o => {{
    if (!C[o.zone]) return;
    const k = per[o.zone] = (per[o.zone] || 0) + 1, [dx, dy] = offs[(k - 1) % offs.length], [cx, cy] = C[o.zone];
    html += `<g class='obj'><circle cx='${{cx + dx}}' cy='${{cy + dy}}' r='6' fill='${{D.kindColor[o.kind] || '#999'}}'
      stroke='#121212' stroke-width='2'/><text x='${{cx + dx}}' y='${{cy + dy + 19}}'>${{esc(o.label.slice(0, 22))}}</text></g>`;
  }});
  $('objects').innerHTML = html;
  $('side').innerHTML = f.side;
  $('clock').textContent = `${{n + 1}} / ${{F.length}} · ${{f.t}}`;
  pos.value = n;
  if (typeof logs === 'function' && $('now')) logs(n);
  if (animate && f.alert) {{
    const el = $('flash'); el.style.setProperty('--c', f.alert.color);
    el.innerHTML = `<b>${{esc(f.alert.title)}}</b> · ${{esc(f.alert.message)}}`; el.classList.add('on');
    clearTimeout(flashT); flashT = setTimeout(() => el.classList.remove('on'), 2600);
  }}
}}
let tab = 'a';
const AL = D.alerts, AC = D.actions, span = Math.max(F.length - 1, 1);
$('ticks').innerHTML = AL.map(a => `<div class='tk' data-n='${{a.n}}' style='left:${{a.n / span * 100}}%; --c:${{a.color}}'
  title='${{esc(a.t + " · " + a.title)}}'></div>`).join('') + "<div class='now' id='now'></div>";
function logs(n) {{
  const al = AL.filter(a => a.n <= n), ac = AC.filter(a => a.n <= n);
  $('tab-a').textContent = `Alerts so far (${{al.length}})`;
  $('tab-c').textContent = `Actions so far (${{ac.length}})`;
  $('tab-a').classList.toggle('on', tab === 'a'); $('tab-c').classList.toggle('on', tab === 'c');
  const rows = tab === 'a'
    ? al.slice().reverse().map(a => `<div class='row${{a.n === n ? " cur" : ""}}' data-n='${{a.n}}' style='--c:${{a.color}}'>
        <span class='w'>${{esc(a.t)}}</span><span><b>${{esc(a.title)}}</b> · ${{esc(a.sev)}}<br><span class='x'>${{esc(a.message)}}</span></span></div>`)
    : ac.slice().reverse().map(a => `<div class='row${{a.n === n ? " cur" : ""}}' data-n='${{a.n}}' style='--c:${{a.color}}'>
        <span class='w'>${{esc(a.t)}}</span><span><b>${{esc(a.name)}}</b> · ${{esc(a.who)}} · ${{esc(a.status)}}<br>
        <span class='x'>${{esc(a.why)}}</span></span></div>`);
  $('log').innerHTML = rows.join('') || `<div class='empty'>${{tab === 'a' ? 'No alerts yet at this point in the footage.'
    : 'The drone has not had to act yet.'}}</div>`;
  $('now').style.left = `${{n / span * 100}}%`;
}}
function jump(n) {{ stop(); i = n; draw(i, false); }}
$('ticks').onclick = e => {{ const t = e.target.closest('.tk'); if (t) jump(+t.dataset.n); }};
$('log').onclick = e => {{ const r = e.target.closest('.row'); if (r) jump(+r.dataset.n); }};
$('tab-a').onclick = () => {{ tab = 'a'; logs(i); }};
$('tab-c').onclick = () => {{ tab = 'c'; logs(i); }};
function stop() {{ clearInterval(timer); timer = null; play.textContent = '▶ Play'; }}
function start() {{
  if (i >= F.length - 1) i = 0;
  play.textContent = '❚❚ Pause';
  timer = setInterval(() => {{ if (i >= F.length - 1) return stop(); i += 1; draw(i, true); }}, +speed.value);
}}
play.onclick = () => timer ? stop() : start();
speed.onchange = () => {{ if (timer) {{ stop(); start(); }} }};
pos.oninput = () => {{ stop(); i = +pos.value; draw(i, false); }};
draw(i, false);
</script></body></html>"""
