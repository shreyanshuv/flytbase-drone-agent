"""One theme for the whole dashboard: near-black panels, one orange accent, square corners,
monospace uppercase labels and a serif page title. Calm by default: colour only where it means something."""
from __future__ import annotations

ACCENT = "#d95b28"
PALETTE = {
    "bg": "#121212", "panel": "#1a1a1a", "panel2": "#202020", "line": "#2a2a2a",
    "text": "#d6d6d6", "strong": "#f0f0f0", "muted": "#8a8a8a", "accent": ACCENT,
}
SEV = {"critical": "#e5484d", "high": "#f2994a", "medium": "#e2b93b", "low": "#46a758", "info": "#8a8a8a"}
RISK = {"critical": "#e5484d", "high": "#f2994a", "elevated": "#e2b93b", "low": "#46a758"}

FONTS = ("@import url('https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700"
         "&family=Geist+Mono:wght@400;600&family=Lora:ital,wght@0,400;0,500;1,400&display=swap');")

# Shared by the main page and the map player iframe (which cannot see the page's CSS).
BASE_CSS = FONTS + """
:root {--bg:#121212; --panel:#1a1a1a; --panel2:#202020; --line:#2a2a2a; --text:#d6d6d6; --strong:#f0f0f0;
  --muted:#8a8a8a; --accent:#d95b28; --mono:'Geist Mono',ui-monospace,monospace; --serif:'Lora',Georgia,serif;}
.meta {font-size:.75rem; color:var(--muted);}
.big {font-size:1.02rem; font-weight:600; color:var(--strong); margin:.25rem 0 .35rem 0;}
.card {background:var(--panel); border:1px solid var(--line); border-radius:2px; padding:.85rem 1rem; margin-bottom:.7rem;}
.sec {font-family:var(--mono); font-size:.68rem; color:var(--muted); text-transform:uppercase; letter-spacing:.12em;
  margin:1rem 0 .45rem 0; display:flex; align-items:center; gap:.45rem;}
.sec:before {content:''; width:6px; height:6px; background:var(--accent); display:inline-block;}
.badge {display:inline-block; border-radius:2px; padding:1px 6px; font-family:var(--mono); font-size:.62rem;
  font-weight:600; letter-spacing:.06em; text-transform:uppercase; color:var(--c); border:1px solid var(--c);}
.tel {display:flex; gap:.4rem; flex-wrap:wrap; margin-top:.4rem;}
.tel span {background:var(--panel2); border:1px solid var(--line); border-radius:2px; padding:.1rem .5rem;
  font-family:var(--mono); font-size:.72rem;}
.alert {border-left:2px solid var(--c); background:var(--panel); padding:.5rem .75rem; margin-bottom:.4rem;}
.alert .m {font-weight:500; font-size:.86rem; margin-top:.2rem; color:var(--strong);}
.alert .r {font-size:.78rem; color:var(--muted); margin-top:.2rem;}
.act {font-size:.84rem; padding:.35rem 0; border-bottom:1px solid var(--line);}
.act .n {font-weight:600; margin-left:.35rem;}
.act .d {display:block; color:var(--muted); font-size:.77rem; margin-top:.15rem;}
.act .e {color:#e2b93b;}
.bar {height:4px; background:var(--panel2); overflow:hidden; margin:.25rem 0 .5rem 0;}
.bar > div {height:100%;}
.trow {display:flex; justify-content:space-between; font-size:.82rem;}
.mode {display:inline-block; font-family:var(--mono); font-weight:600; font-size:.72rem; letter-spacing:.1em;
  padding:.12rem .5rem; border:1px solid var(--c); color:var(--c);}
"""

PAGE_CSS = BASE_CSS + """
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {font-family:'Geist',sans-serif;}
.block-container {padding-top:2.4rem; max-width:1400px;}
[data-testid="stSidebarNav"] a span {font-size:.92rem;}
.brand {font-family:var(--mono); font-weight:600; letter-spacing:.16em; font-size:.72rem; color:var(--muted);
  display:flex; align-items:center; gap:.5rem; margin-bottom:.4rem;}
.brand:before {content:''; width:8px; height:8px; background:var(--accent);}
.pagehead {margin-bottom:1.1rem;}
.pagehead h2 {margin:0 0 .2rem 0; font-family:var(--serif); font-weight:400; font-size:1.9rem; color:var(--strong);}
.pagehead p {color:var(--muted); margin:0; font-size:.93rem; max-width:62rem;}
.status {display:flex; flex-wrap:wrap; gap:1.2rem; margin:0 0 1.1rem 0; font-family:var(--mono); font-size:.7rem;
  letter-spacing:.06em; text-transform:uppercase; color:var(--muted); border-bottom:1px solid var(--line); padding-bottom:.6rem;}
.status b {color:var(--strong); font-weight:600;}
.dot {display:inline-block; width:6px; height:6px; margin-right:6px; vertical-align:middle;}
.banner {padding:1rem 1.2rem; margin-bottom:1.1rem; border:1px solid var(--line); border-left:3px solid var(--c);
  background:var(--panel);}
.banner .t {font-family:var(--serif); font-size:1.35rem; color:var(--strong);}
.banner .s {color:var(--text); margin-top:.3rem; font-size:.92rem;}
.kpi {background:var(--panel); border:1px solid var(--line); padding:.9rem 1rem; height:100%;}
.kpi .v {font-family:var(--serif); font-size:2rem; line-height:1.1; color:var(--strong);}
.kpi .l {font-size:.86rem; color:var(--text); margin-top:.2rem;}
.kpi .h {font-family:var(--mono); font-size:.66rem; color:var(--muted); margin-top:.2rem; text-transform:uppercase;
  letter-spacing:.05em;}
.tl {border-left:1px solid var(--line); margin-left:.4rem; padding-left:.9rem;}
.tl .s {position:relative; font-size:.84rem; padding:.18rem 0;}
.tl .s:before {content:''; position:absolute; left:-1.18rem; top:.55rem; width:7px; height:7px; background:var(--c,#8a8a8a);}
.res {background:var(--panel); border:1px solid var(--line); padding:.6rem .8rem; margin-bottom:.5rem;}
.res .w {font-family:var(--mono); font-size:.68rem; color:var(--muted); text-transform:uppercase;}
.res .o {font-weight:600; font-size:.93rem; margin:.15rem 0; color:var(--strong);}
.res .x {font-size:.8rem; color:var(--muted);}
.cap td, .cap th {padding:.4rem .6rem; border-bottom:1px solid var(--line); font-size:.85rem;}
.cap th {color:var(--muted); font-weight:500; text-align:left; font-family:var(--mono); font-size:.7rem;
  text-transform:uppercase; letter-spacing:.06em;}
.cap {border-collapse:collapse; width:100%;}
.stButton button, .stDownloadButton button {border-radius:2px;}
.stButton button[kind="primary"] {background:var(--accent); border-color:var(--accent); font-family:var(--mono);
  text-transform:uppercase; letter-spacing:.08em; font-size:.75rem;}
.st-key-ask_fab {position:fixed; bottom:26px; right:30px; z-index:1000; width:auto !important;}
.st-key-ask_fab button {border-radius:2px; padding:.65rem 1.1rem; font-family:var(--mono); font-weight:600;
  text-transform:uppercase; letter-spacing:.08em; font-size:.75rem; background:var(--accent); color:white; border:0;
  box-shadow:0 8px 28px rgba(0,0,0,.5);}
.st-key-ask_fab button:hover {background:#e86a37; color:white;}
"""


def page_style() -> str:
    return f"<style>{PAGE_CSS}</style>"
