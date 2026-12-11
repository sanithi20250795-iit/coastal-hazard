"""CoastalSafe dashboard (modern dark theme).  Run from the project root:  streamlit run app/dashboard.py

Screens: Login, Dashboard (map + overview), Beach detail, 48-hour timeline, Alerts.
Matara photo: put your picture at  assets/matara.jpg  (jpg, jpeg, png or webp).
The login is a DEMO (any email + password is accepted). It does not protect anything.
"""
import base64
import inspect
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from config import LOCAL_TZ, SKILLS, SPOTS  # noqa: E402
from src import live  # noqa: E402

st.set_page_config(page_title="CoastalSafe", page_icon="🌊", layout="wide", initial_sidebar_state="collapsed")

ASSETS = Path(__file__).resolve().parents[1] / "assets"
PHOTO_SPOTS = {"Matara"}          # only these beaches show a photo banner


def stretch(fn):
    """Full-width widget argument that works on old and new Streamlit versions."""
    return {"width": "stretch"} if "width" in inspect.signature(fn).parameters else {"use_container_width": True}


def centered_columns(spec):
    if "vertical_alignment" in inspect.signature(st.columns).parameters:
        return st.columns(spec, vertical_alignment="center")
    return st.columns(spec)


COLORS = {0: "#34d399", 1: "#fbbf24", 2: "#f87171"}
BADGE = {0: ("rgba(52,211,153,.15)", "#34d399"), 1: ("rgba(251,191,36,.15)", "#fbbf24"), 2: ("rgba(248,113,113,.16)", "#f87171")}
CELL = {0: ("rgba(52,211,153,.20)", "#34d399"), 1: ("rgba(251,191,36,.22)", "#fbbf24"), 2: ("rgba(248,113,113,.28)", "#fca5a5")}
LABEL = {0: "Low", 1: "Moderate", 2: "High"}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {--card:rgba(255,255,255,.045); --line:rgba(255,255,255,.09); --tx:#e8eef8; --mu:#8fa3bf;
       --ac:#2dd4bf; --ac2:#38bdf8; --solid:#0f1a2d}
html, body, .stApp, button, input, textarea {font-family:'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif !important}
.stApp {color:var(--tx);
  background:radial-gradient(1100px 560px at 8% -8%, rgba(45,212,191,.14), transparent 60%),
             radial-gradient(900px 500px at 100% 0%, rgba(56,189,248,.12), transparent 55%), #0a1220}
header[data-testid="stHeader"] {background:transparent}
footer, .stDeployButton {visibility:hidden; height:0}
.block-container {padding-top:3.2rem; max-width:1280px}

/* pill radios (navigation + skill level); first block = newer Streamlit, second = older */
label[data-testid="stRadioOption"] {background:var(--card); border:1px solid var(--line); padding:6px 18px; border-radius:999px;
  margin:0; cursor:pointer; transition:all .15s}
label[data-testid="stRadioOption"] > div > div:first-child {display:none}
label[data-testid="stRadioOption"]:hover {border-color:var(--ac)}
label[data-testid="stRadioOption"][data-selected="true"] {background:linear-gradient(135deg,#2dd4bf,#38bdf8); border-color:transparent}
label[data-testid="stRadioOption"][data-selected="true"] p {color:#04222b !important; font-weight:700}
label[data-testid="stRadioOption"] p {font-size:.9rem; font-weight:500}
div[role="radiogroup"] {gap:6px; flex-wrap:wrap}
div[role="radiogroup"] label[data-baseweb="radio"] {background:var(--card); border:1px solid var(--line);
  padding:6px 18px; border-radius:999px; margin:0; cursor:pointer}
div[role="radiogroup"] label[data-baseweb="radio"] > div:first-child {display:none}
div[role="radiogroup"] label[data-baseweb="radio"]:has(input:checked) {background:linear-gradient(135deg,#2dd4bf,#38bdf8); border-color:transparent}
div[role="radiogroup"] label[data-baseweb="radio"]:has(input:checked) p {color:#04222b !important; font-weight:700}

/* buttons */
.stButton > button, .stDownloadButton > button {border-radius:12px; border:1px solid var(--line); background:var(--card);
  color:var(--tx); font-weight:600; transition:all .15s}
.stButton > button:hover, .stDownloadButton > button:hover {border-color:var(--ac); color:var(--ac)}
.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primaryFormSubmit"] {
  background:linear-gradient(135deg,#2dd4bf,#38bdf8); border:none; color:#04222b; font-weight:700}
.stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {color:#04222b; filter:brightness(1.08)}
[data-testid="stForm"] {border:1px solid var(--line); border-radius:18px; background:var(--card); padding:18px 20px}

/* components */
.brand {font-size:1.35rem; font-weight:800; letter-spacing:-.4px; color:var(--tx); display:flex; align-items:center; gap:10px}
.brand .logo {width:34px; height:34px; border-radius:10px; display:inline-flex; align-items:center; justify-content:center;
  background:linear-gradient(135deg,#2dd4bf,#38bdf8); font-size:1.1rem}
.brand b {color:var(--ac)}
.user-chip {text-align:right; color:var(--mu); font-size:.9rem; padding-top:8px}
.eyebrow {color:var(--mu); font-size:.72rem; letter-spacing:.12em; text-transform:uppercase; font-weight:600}
.h1 {font-size:1.9rem; font-weight:800; letter-spacing:-.8px; margin:0 0 2px}
.muted {color:var(--mu); font-size:.9rem}
.cs-card {background:var(--card); border:1px solid var(--line); border-radius:18px; padding:16px 18px; margin-bottom:12px; backdrop-filter:blur(8px)}
.cs-title {font-weight:700; margin-bottom:8px}
.cs-badge {display:inline-block; padding:3px 12px; border-radius:999px; font-size:.78rem; font-weight:700; letter-spacing:.02em}
.cs-tag {font-size:.68rem; color:#fbbf24; background:rgba(251,191,36,.12); border-radius:999px; padding:2px 9px; margin-left:8px; font-weight:600}
.stat {background:var(--card); border:1px solid var(--line); border-radius:18px; padding:16px 18px; height:100%}
.stat .n {font-size:2.1rem; font-weight:800; line-height:1.1; letter-spacing:-1px}
.stat .l {color:var(--mu); font-size:.82rem; margin-top:2px}
.bc-top {display:flex; align-items:center; margin-bottom:8px}
.bc-top b {font-size:1.05rem}
.bc-stats {display:flex; gap:16px; color:var(--mu); font-size:.85rem; flex-wrap:wrap}
.bc-stats span b {color:var(--tx); font-weight:600}
.hero {height:280px; border-radius:22px; background-size:cover; background-position:center; position:relative; overflow:hidden;
  margin-bottom:16px; border:1px solid var(--line)}
.hero .ov {position:absolute; left:26px; bottom:20px; right:26px}
.hero .ov .t {font-size:2.2rem; font-weight:800; letter-spacing:-1px; color:#fff; text-shadow:0 2px 14px rgba(0,0,0,.55)}
.hero .ov .s {color:#dbe7f5; font-size:.95rem; text-shadow:0 1px 8px rgba(0,0,0,.6)}
.hero-empty {display:flex; align-items:center; justify-content:center; color:var(--mu); border:2px dashed var(--line);
  background:var(--card); font-size:.95rem}
.lvl {border-radius:20px; padding:20px 24px; border:1px solid var(--line); height:100%}
.lvl .t {font-size:1.7rem; font-weight:800; letter-spacing:-.6px}
.tile {background:var(--card); border:1px solid var(--line); border-radius:18px; padding:14px 16px; height:100%}
.tile .l {color:var(--mu); font-size:.78rem; font-weight:600; letter-spacing:.04em; text-transform:uppercase}
.tile .v {font-size:1.9rem; font-weight:800; letter-spacing:-.8px; margin:2px 0}
.tile .s {color:var(--mu); font-size:.82rem}
.factor {display:flex; gap:10px; padding:7px 0; border-bottom:1px solid var(--line)}
.factor:last-child {border-bottom:none}
.reco {border-radius:18px; padding:16px 18px; border:1px solid rgba(45,212,191,.35); background:rgba(45,212,191,.08)}
.cs-alert {display:flex; gap:14px; align-items:flex-start; background:var(--card); border:1px solid var(--line);
  border-left-width:4px; border-radius:16px; padding:14px 18px; margin-bottom:12px}
.cs-alert .when {margin-left:auto; color:var(--mu); font-size:.8rem; white-space:nowrap; text-align:right}
.login-panel {border-radius:24px; padding:44px 38px; height:100%; border:1px solid var(--line);
  background:linear-gradient(160deg, rgba(45,212,191,.22), rgba(56,189,248,.10) 55%, rgba(255,255,255,.03))}
.login-panel .big {font-size:2.5rem; font-weight:800; letter-spacing:-1.2px; line-height:1.1; margin:26px 0 10px}
.login-panel .feat {display:flex; gap:12px; align-items:center; padding:8px 0; color:#d5e3f3}
.tl-wrap {overflow-x:auto; border:1px solid var(--line); border-radius:18px; background:var(--card)}
table.tl {border-collapse:collapse; width:100%; font-size:.85rem; color:var(--tx)}
table.tl th, table.tl td {padding:8px 9px; text-align:center; border-bottom:1px solid var(--line); white-space:nowrap}
table.tl th {color:var(--mu); font-weight:600}
table.tl th.day {background:rgba(255,255,255,.05); color:var(--tx); border-left:1px solid var(--line)}
table.tl td.rl {text-align:left; font-weight:600; position:sticky; left:0; background:var(--solid); color:var(--tx)}
.hz {border-radius:8px; padding:5px 8px; font-weight:700; font-size:.76rem}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ----------------------------------------------------------------------------- state
for _k, _v in {"logged_in": False, "user": "Operator", "nav": "Dashboard", "view": "list", "beach": None}.items():
    st.session_state.setdefault(_k, _v)


def logout():
    st.session_state.logged_in = False


def nav_changed():
    st.session_state.view = "list"
    st.session_state.beach = None


def open_beach(spot, view="detail"):
    st.session_state.nav = "Beaches"
    st.session_state.beach = spot
    st.session_state.view = view


# ----------------------------------------------------------------------------- data
@st.cache_data(ttl=3600, show_spinner=False)
def _load(spot):
    res = live.run(spot)                      # errors are raised so a failure is never cached
    return res["df"], res["meta"]


def get_spot(spot):
    try:
        df, meta = _load(spot)
        return df, meta, None
    except Exception as exc:
        return None, None, str(exc)


# ----------------------------------------------------------------------------- photo
def find_photo(spot):
    for ext in ("jpg", "jpeg", "png", "webp"):
        p = ASSETS / f"{spot.lower()}.{ext}"
        if p.exists():
            return p
    return None


@st.cache_data(show_spinner=False)
def photo_uri(path, mtime):
    """Resize to a web-friendly size and return a data: URI (cached; refreshed when the file changes)."""
    from PIL import Image
    img = Image.open(path).convert("RGB")
    img.thumbnail((1800, 1800))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=84)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def hero_html(spot, lv):
    """Photo banner. Only beaches in PHOTO_SPOTS get one; everything else shows a plain title."""
    if spot not in PHOTO_SPOTS:
        return f"<div class='h1' style='margin:6px 0 14px'>{spot} Beach</div>"
    p = find_photo(spot)
    if p is None:
        return f"<div class='hero hero-empty'>Add your photo here: save it as assets/{spot.lower()}.jpg and refresh</div>"
    uri = photo_uri(str(p), p.stat().st_mtime)
    bg = f"background-image:linear-gradient(180deg,rgba(10,18,32,0) 35%,rgba(10,18,32,.88) 100%),url({uri})"
    return (f"<div class='hero' style=\"{bg}\"><div class='ov'><div class='t'>{spot} Beach</div>"
            f"<div class='s'>Southern Province, Sri Lanka &nbsp;·&nbsp; {badge(lv, 'Hazard: ' + LABEL[lv])}</div></div></div>")


# ----------------------------------------------------------------------------- helpers
def badge(level, text=None):
    bg, fg = BADGE[level]
    return f"<span class='cs-badge' style='background:{bg};color:{fg}'>{text or '● ' + LABEL[level]}</span>"


def num(x, fmt="{:.1f}"):
    return "–" if x is None or pd.isna(x) else fmt.format(x)


def compass(deg):
    if deg is None or pd.isna(deg):
        return ""
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int((deg + 22.5) // 45) % 8]


def top_level(df, skill, hours=24):
    return int(df[f"level_{skill}"].head(hours).max())


def _first_run(d, mask):
    if not mask.any():
        return None
    start = int(np.argmax(mask))
    end = start
    while end + 1 < len(mask) and mask[end + 1]:
        end += 1
    return d["time_local"].iloc[start], d["time_local"].iloc[end] + pd.Timedelta(hours=1)


def top_window(df, skill, hours=24):
    """First unbroken run of the highest level in the next `hours` hours -> (start, end) or None."""
    d = df.head(hours)
    lvl = d[f"level_{skill}"].to_numpy()
    return None if lvl.max() == 0 else _first_run(d, lvl == lvl.max())


def elevated_window(df, skill, hours=24):
    """First unbroken run of any elevated level (MODERATE or HIGH) -> (start, end) or None."""
    d = df.head(hours)
    return _first_run(d, d[f"level_{skill}"].to_numpy() > 0)


def win_text(w):
    if w is None:
        return ""
    a, b = w
    return f"{a:%H:%M} – {b:%H:%M}" if a.date() == b.date() else f"{a:%H:%M} – {b:%a %H:%M}"


def next_high_tide(d):
    t = d["tide_h"].to_numpy()
    for i in range(1, len(t) - 1):
        if t[i] >= t[i - 1] and t[i] > t[i + 1]:
            return d["time_local"].iloc[i]
    return None


def tile(label, value, sub=""):
    return f"<div class='tile'><div class='l'>{label}</div><div class='v'>{value}</div><div class='s'>{sub}&nbsp;</div></div>"


def factor_icon(text):
    t = text.lower()
    return "💨" if "wind" in t else "🌙" if "tide" in t else "🌊"


def recommendation(level, skill, win):
    s = f"{skill.capitalize()}s"
    if level == 0:
        return f"Conditions look suitable for {skill}s over the next 24 hours. Keep an eye on changes."
    if level == 1:
        return f"Take extra care. {s} should avoid {win_text(win)} or choose a more sheltered spot."
    return f"Not recommended for {s} between {win_text(win)}. Stay out of the water or wait for conditions to ease."


# ----------------------------------------------------------------------------- login
def page_login():
    _, mid, _ = st.columns([1, 6, 1])
    with mid:
        left, right = st.columns([1.15, 1])
        with left:
            st.markdown(
                "<div class='login-panel'><div class='brand'><span class='logo'>🌊</span><span>Coastal<b>Safe</b></span></div>"
                "<div class='big'>Local data.<br>Safer seas.</div>"
                "<div class='muted' style='font-size:1rem'>Accurate coastal hazard forecasts for a safer tomorrow.</div><br>"
                "<div class='feat'>🌊 &nbsp;Locally corrected forecasts</div>"
                "<div class='feat'>🛡️ &nbsp;Hazard level by skill level</div>"
                "<div class='feat'>📍 &nbsp;Validated at Matara, extended to nearby beaches</div></div>", unsafe_allow_html=True)
        with right:
            st.markdown("<div style='height:18px'></div><div class='h1'>Welcome back</div>"
                        "<div class='muted' style='margin-bottom:14px'>Sign in to see today's beach conditions.</div>", unsafe_allow_html=True)
            with st.form("login"):
                email = st.text_input("Email / Username")
                pw = st.text_input("Password", type="password")
                ok = st.form_submit_button("Log In", type="primary", **stretch(st.form_submit_button))
            st.button("Create Account", disabled=True, **stretch(st.button))
            st.caption("Demo login: any email and password works. Accounts are not implemented yet.")
    if ok:
        if email.strip() and pw:
            st.session_state.logged_in = True
            st.session_state.user = email.split("@")[0].strip().title() or "Operator"
            st.rerun()
        else:
            st.error("Enter an email/username and a password.")


# ----------------------------------------------------------------------------- shared header
def header():
    c1, c2, c3 = st.columns([2.2, 3, 2.4])
    c1.markdown("<div class='brand'><span class='logo'>🌊</span><span>Coastal<b>Safe</b></span></div>", unsafe_allow_html=True)
    with c2:
        st.radio("Navigation", ["Dashboard", "Beaches", "Alerts"], horizontal=True, key="nav",
                 label_visibility="collapsed", on_change=nav_changed)
    with c3:
        a, b = st.columns([3, 2])
        a.markdown(f"<div class='user-chip'>👤 {st.session_state.user}</div>", unsafe_allow_html=True)
        b.button("Log out", on_click=logout, **stretch(st.button))
    s1, s2 = st.columns([1, 5])
    s1.markdown("<div class='eyebrow' style='padding-top:10px'>Skill level</div>", unsafe_allow_html=True)
    with s2:
        return st.radio("Skill level", [s.capitalize() for s in SKILLS], horizontal=True, key="skill_label",
                        label_visibility="collapsed").lower()


# ----------------------------------------------------------------------------- dashboard
# Key-free OpenStreetMap tiles in their normal bright colours.
# (CARTO's dark tiles now require an API key and show an "API KEY REQUIRED" watermark without one.)
MAP_STYLE = {
    "version": 8,
    "sources": {"osm": {"type": "raster", "tileSize": 256, "maxzoom": 19,
                        "attribution": "© OpenStreetMap contributors",
                        "tiles": ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"]}},
    "layers": [{"id": "bg", "type": "background", "paint": {"background-color": "#e9eff5"}},
               {"id": "osm", "type": "raster", "source": "osm"}],
}


def map_figure(data, skill):
    pos = {"Matara": "top center", "Weligama": "top center", "Midigama": "bottom center", "Hikkaduwa": "top center"}
    traces = []
    for spot, (df, _, err) in data.items():
        if df is None:
            color, hover = "#8896a5", f"{spot}: unavailable"
        else:
            lv = top_level(df, skill)
            color, hover = COLORS[lv], f"{spot}: {LABEL[lv]} (next 24 h)"
        lat, lon = [SPOTS[spot]["lat"]], [SPOTS[spot]["lon"]]
        traces.append(dict(lat=lat, lon=lon, mode="markers", hoverinfo="skip", marker=dict(size=40, color=color, opacity=.28)))
        traces.append(dict(lat=lat, lon=lon, mode="markers+text", text=[spot], textposition=pos.get(spot, "top center"),
                           textfont=dict(color="#0f1a2d", size=14), hovertext=[hover], hoverinfo="text",
                           marker=dict(size=18, color=color)))
    center, zoom = dict(lat=6.02, lon=80.33), 8.6
    if hasattr(go, "Scattermap"):
        fig = go.Figure([go.Scattermap(**t) for t in traces])
        fig.update_layout(map=dict(style=MAP_STYLE, center=center, zoom=zoom))
    else:
        fig = go.Figure([go.Scattermapbox(**t) for t in traces])
        fig.update_layout(mapbox=dict(style=MAP_STYLE, center=center, zoom=zoom))
    fig.update_layout(height=470, margin=dict(l=0, r=0, t=0, b=0), showlegend=False, paper_bgcolor="rgba(0,0,0,0)")
    return fig


def page_dashboard(data, skill):
    ok = {s: v[0] for s, v in data.items() if v[0] is not None}
    levels = {s: top_level(df, skill) for s, df in ok.items()}
    first_meta = next((v[1] for v in data.values() if v[1]), None)
    upd = f"{pd.Timestamp(first_meta['fetched_at_utc']).tz_convert(LOCAL_TZ):%a %H:%M}" if first_meta else "–"
    st.markdown(f"<div class='eyebrow'>Southern coast · Sri Lanka</div><div class='h1'>Hazard overview</div>"
                f"<div class='muted' style='margin-bottom:14px'>Next 24 hours for {skill}s · updated {upd}</div>", unsafe_allow_html=True)

    cnt = {k: sum(1 for v in levels.values() if v == k) for k in (2, 1, 0)}
    calm = min(ok, key=lambda s: (levels[s], ok[s]["hs_corr"].head(24).max())) if ok else "–"
    t = st.columns(4)
    for col, k in zip(t[:3], (2, 1, 0)):
        col.markdown(f"<div class='stat'><div class='n' style='color:{COLORS[k]}'>{cnt[k]}</div>"
                     f"<div class='l'>{LABEL[k]} hazard {'beach' if cnt[k] == 1 else 'beaches'}</div></div>", unsafe_allow_html=True)
    t[3].markdown(f"<div class='stat'><div class='n' style='font-size:1.6rem;padding-top:6px'>{calm}</div>"
                  f"<div class='l'>Calmest conditions</div></div>", unsafe_allow_html=True)
    st.write("")

    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(map_figure(data, skill), **stretch(st.plotly_chart), config={"displayModeBar": False})
    with right:
        st.markdown("<div class='cs-title' style='margin-bottom:10px'>Beaches</div>", unsafe_allow_html=True)
        for spot, (df, _, err) in data.items():
            a, b = centered_columns([6, 1])
            tag = "" if SPOTS[spot]["validated"] else "<span class='cs-tag'>not validated</span>"
            if df is None:
                a.markdown(f"<div class='cs-card'><div class='bc-top'><b>{spot}</b></div><div class='muted'>Forecast unavailable</div></div>",
                           unsafe_allow_html=True)
                continue
            lv = levels[spot]
            d24 = df.head(24)
            a.markdown(f"<div class='cs-card' style='border-left:4px solid {COLORS[lv]}'>"
                       f"<div class='bc-top'><b>{spot}</b>{tag}<span style='margin-left:auto'>{badge(lv)}</span></div>"
                       f"<div class='bc-stats'><span>🌊 <b>{num(d24['hs_corr'].max())} m</b> max</span>"
                       f"<span>⏱ <b>{num(d24['tm_corr'].mean(), '{:.0f}')} s</b></span>"
                       f"<span>💨 <b>{num(d24['wind_corr'].mean() * 3.6, '{:.0f}')} km/h</b></span></div></div>", unsafe_allow_html=True)
            b.button("›", key=f"open_{spot}", on_click=open_beach, args=(spot,))


# ----------------------------------------------------------------------------- beach detail
def wave_chart(df):
    d = df.head(48)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["time_local"], y=d["f_hs"], name="Raw forecast", line=dict(color="#8fa3bf", width=2, dash="dot")))
    fig.add_trace(go.Scatter(x=d["time_local"], y=d["hs_corr"], name="Corrected for local conditions",
                             line=dict(color="#2dd4bf", width=3), fill="tozeroy", fillcolor="rgba(45,212,191,.12)"))
    fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#c9d6e8"), legend=dict(orientation="h", y=1.13, x=0), hovermode="x unified",
                      xaxis=dict(gridcolor="rgba(255,255,255,.06)"),
                      yaxis=dict(title="Wave height (m)", gridcolor="rgba(255,255,255,.06)", rangemode="tozero"))
    return fig


def page_detail(spot, data, skill):
    df, meta, err = data[spot]
    st.button("‹ Back to beaches", key="back_list", on_click=nav_changed)
    if df is None:
        st.error(f"Forecast unavailable for {spot}: {err}")
        return
    lv = top_level(df, skill)
    st.markdown(hero_html(spot, lv), unsafe_allow_html=True)

    d24 = df.head(24)
    now = df.iloc[0]
    ew, pw = elevated_window(df, skill), top_window(df, skill)
    bg, fg = BADGE[lv]
    nxt = ("No elevated risk expected." if ew is None else
           f"<div style='font-size:1.4rem;font-weight:700'>{win_text(ew)}</div><div class='muted'>peak risk {win_text(pw)}</div>")
    c1, c2 = st.columns([3, 2])
    c1.markdown(f"<div class='lvl' style='background:{bg};border-color:{fg}55'><div class='eyebrow' style='color:{fg}'>Hazard for {skill}s</div>"
                f"<div class='t' style='color:{fg}'>● {LABEL[lv]} hazard</div>"
                f"<div class='muted'>Highest level in the next 24 hours</div></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='lvl' style='background:var(--card)'><div class='eyebrow'>Next 24 hours</div><div style='margin-top:6px'>{nxt}</div></div>",
                unsafe_allow_html=True)
    st.write("")

    m = st.columns(4)
    m[0].markdown(tile("Wave height", f"{num(now['hs_corr'])} m", f"{num(d24['hs_corr'].min())} – {num(d24['hs_corr'].max())} m today"), unsafe_allow_html=True)
    m[1].markdown(tile("Wave period", f"{num(now['tm_corr'], '{:.0f}')} s",
                       f"{num(d24['tm_corr'].min(), '{:.0f}')} – {num(d24['tm_corr'].max(), '{:.0f}')} s today"), unsafe_allow_html=True)
    wdir = compass(now.get("f_winddir"))
    m[2].markdown(tile("Wind", f"{num(now['wind_corr'] * 3.6, '{:.0f}')} km/h", f"from the {wdir}" if wdir else ""), unsafe_allow_html=True)
    nh = next_high_tide(d24)
    m[3].markdown(tile("Tide", "Rising" if now["tide_rate"] > 0 else "Falling", f"next high {nh:%H:%M}" if nh is not None else ""),
                  unsafe_allow_html=True)
    st.write("")

    st.markdown("<div class='cs-card'><div class='cs-title'>Wave height · next 48 hours</div>"
                "<div class='muted'>Raw global forecast vs. corrected with local buoy data</div></div>", unsafe_allow_html=True)
    st.plotly_chart(wave_chart(df), **stretch(st.plotly_chart), config={"displayModeBar": False})

    peak_pool = d24[d24[f"level_{skill}"] == lv]
    peak = peak_pool.loc[peak_pool["hs_corr"].idxmax()] if len(peak_pool) else d24.iloc[0]
    items = [x for x in str(peak[f"drivers_{skill}"] or "").split("; ") if x] or ["no single dominant factor"]
    factors = "".join(f"<div class='factor'><span>{factor_icon(it)}</span><span>{it[0].upper() + it[1:]}</span></div>" for it in items)
    extra = "" if SPOTS[spot]["validated"] else \
        "<div class='muted' style='margin-top:8px'>This beach uses the Matara model on its own forecast (extension, not validated).</div>"
    k1, k2 = st.columns(2)
    k1.markdown(f"<div class='cs-card' style='height:100%'><div class='cs-title'>Key factors</div>{factors}</div>", unsafe_allow_html=True)
    k2.markdown(f"<div class='reco' style='height:100%'><div class='cs-title'>💡 Recommendation</div>{recommendation(lv, skill, pw)}{extra}</div>",
                unsafe_allow_html=True)
    st.write("")
    b1, b2 = st.columns(2)
    b1.button("View 48-hour forecast", type="primary", **stretch(st.button), on_click=open_beach, args=(spot, "timeline"))
    b2.download_button("Download daily summary", live.summary_text(df, skill, meta), file_name=f"{spot.lower()}_summary.txt",
                       **stretch(st.download_button))


# ----------------------------------------------------------------------------- timeline
def timeline_html(df, which):
    d = df.head(48).copy()
    d["blk"] = np.arange(len(d)) // 3                       # 3-hour blocks; level = worst hour in the block
    g = d.groupby("blk")
    t0 = g["time_local"].first().tolist()
    hs, tm = g["hs_corr"].mean().tolist(), g["tm_corr"].mean().tolist()
    wind = (g["wind_corr"].mean() * 3.6).tolist()
    skills = SKILLS if which == "All Skill Levels" else (which.lower(),)
    lv = {s: g[f"level_{s}"].max().astype(int).tolist() for s in skills}

    today = t0[0].date()
    days = []
    for t in t0:
        n = (t.date() - today).days
        lab = f"{'Today' if n == 0 else 'Tomorrow' if n == 1 else t.strftime('%a')} · {t:%d %b}"
        if days and days[-1][0] == lab:
            days[-1][1] += 1
        else:
            days.append([lab, 1])

    h = "<div class='tl-wrap'><table class='tl'>"
    h += "<tr><th></th>" + "".join(f"<th colspan='{n}' class='day'>{lab}</th>" for lab, n in days) + "</tr>"
    h += "<tr><th></th>" + "".join(f"<th>{t:%H:%M}</th>" for t in t0) + "</tr>"
    for s in skills:
        name = "Hazard level" if len(skills) == 1 else f"Hazard · {s.capitalize()}"
        cells = "".join(f"<td><div class='hz' style='background:{CELL[v][0]};color:{CELL[v][1]}'>{LABEL[v]}</div></td>" for v in lv[s])
        h += f"<tr><td class='rl'>{name}</td>{cells}</tr>"
    h += "<tr><td class='rl'>Wave height (m)</td>" + "".join(f"<td>{num(v)}</td>" for v in hs) + "</tr>"
    h += "<tr><td class='rl'>Wave period (s)</td>" + "".join(f"<td>{num(v, '{:.0f}')}</td>" for v in tm) + "</tr>"
    h += "<tr><td class='rl'>Wind (km/h)</td>" + "".join(f"<td>{num(v, '{:.0f}')}</td>" for v in wind) + "</tr>"
    return h + "</table></div>"


def page_timeline(spot, data, skill):
    df, meta, err = data[spot]
    st.button("‹ Back", key="back_detail", on_click=open_beach, args=(spot, "detail"))
    st.markdown(f"<div class='eyebrow'>{spot} Beach</div><div class='h1' style='margin-bottom:12px'>48-hour forecast</div>", unsafe_allow_html=True)
    if df is None:
        st.error(f"Forecast unavailable for {spot}: {err}")
        return
    options = ["All Skill Levels", "Beginner", "Intermediate", "Advanced"]
    which = st.radio("Skill level", options, index=SKILLS.index(skill) + 1, horizontal=True, key="tl_skill", label_visibility="collapsed")
    st.write("")
    st.markdown(timeline_html(df, which), unsafe_allow_html=True)
    st.caption("Values are corrected using local buoy measurements. Each 3-hour column shows the highest hazard level in that block. "
               "Forecast accuracy may vary.")


# ----------------------------------------------------------------------------- beaches list
def page_beaches(data, skill):
    st.markdown("<div class='eyebrow'>Explore</div><div class='h1' style='margin-bottom:14px'>Beaches</div>", unsafe_allow_html=True)
    cols = st.columns(2)
    for i, (spot, (df, _, err)) in enumerate(data.items()):
        with cols[i % 2]:
            tag = "" if SPOTS[spot]["validated"] else "<span class='cs-tag'>not validated</span>"
            if df is None:
                st.markdown(f"<div class='cs-card'><div class='bc-top'><b>{spot}</b></div><div class='muted'>Forecast unavailable</div></div>",
                            unsafe_allow_html=True)
                continue
            lv = top_level(df, skill)
            d24 = df.head(24)
            st.markdown(f"<div class='cs-card' style='border-left:4px solid {COLORS[lv]}'>"
                        f"<div class='bc-top'><b>{spot}</b>{tag}<span style='margin-left:auto'>{badge(lv)}</span></div>"
                        f"<div class='bc-stats'><span>🌊 <b>{num(d24['hs_corr'].max())} m</b> max wave height today</span></div></div>",
                        unsafe_allow_html=True)
            st.button("View details", key=f"det_{spot}", on_click=open_beach, args=(spot,))
            st.write("")


# ----------------------------------------------------------------------------- alerts
def build_alerts(data, skill):
    items = []          # (sort, icon, title, text, when, level or None)
    first_meta = None
    for spot, (df, meta, err) in data.items():
        if df is None:
            continue
        first_meta = first_meta or meta
        stamp = pd.Timestamp(meta["fetched_at_utc"]).tz_convert(LOCAL_TZ)
        when = f"{stamp:%a, %H:%M}"
        lvl = df[f"level_{skill}"].head(24)
        top = int(lvl.max())
        w = top_window(df, skill)
        hmax = df["hs_corr"].head(24).max()
        if top == 2:
            items.append((0, "🔺", f"High hazard · {spot}", f"Large waves (up to {num(hmax)} m) expected from {win_text(w).replace(' – ', ' to ')}. "
                          f"Not suitable for {skill}s.", when, 2))
        elif top == 1:
            items.append((1, "⚠️", f"Moderate hazard · {spot}", f"Wave height up to {num(hmax)} m between {win_text(w).replace(' – ', ' and ')} "
                          f"will exceed the comfortable range for {skill}s.", when, 1))
        if lvl.iloc[0] > 0 and (lvl == 0).any():
            t = df["time_local"].iloc[int(np.argmax((lvl == 0).to_numpy()))]
            items.append((3, "✅", f"Conditions improving · {spot}", f"Hazard level reduced to Low from {t:%H:%M}.", when, 0))
        if meta["mode"] != "live":
            items.append((2, "⚠️", f"Forecast source unreachable · {spot}",
                          f"Showing the last stored forecast ({meta['age_hours']} h old, mode: {meta['mode']}).", when, None))
    if first_meta:
        stamp = pd.Timestamp(first_meta["fetched_at_utc"]).tz_convert(LOCAL_TZ)
        items.append((2, "ℹ️", "Forecast update", f"Forecast refreshed {first_meta['age_hours']} h ago and corrected with the "
                      "Matara buoy model.", f"{stamp:%a, %H:%M}", None))
    return sorted(items, key=lambda x: x[0])


def page_alerts(data, skill):
    st.markdown("<div class='eyebrow'>Notifications</div><div class='h1' style='margin-bottom:14px'>Alerts</div>", unsafe_allow_html=True)
    items = build_alerts(data, skill)
    if not items:
        st.info("No alerts right now.")
    for _, icon, title, text, when, lv in items:
        color = COLORS[lv] if lv is not None else "#38bdf8"
        b = badge(lv) if lv is not None else "<span class='cs-badge' style='background:rgba(56,189,248,.15);color:#38bdf8'>Info</span>"
        st.markdown(f"<div class='cs-alert' style='border-left-color:{color}'><div style='font-size:1.4rem'>{icon}</div><div><b>{title}</b><br>"
                    f"<span class='muted'>{text}</span></div><div class='when'>{when}<br>{b}</div></div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- app
if not st.session_state.logged_in:
    page_login()
    st.stop()

skill = header()
st.write("")
with st.spinner("Fetching the latest forecasts ..."):
    data = {spot: get_spot(spot) for spot in SPOTS}
if all(v[0] is None for v in data.values()):
    st.error(f"Forecast unavailable: {next(iter(data.values()))[2]}")
    st.stop()

nav, view, beach = st.session_state.nav, st.session_state.view, st.session_state.beach
if nav == "Dashboard":
    page_dashboard(data, skill)
elif nav == "Alerts":
    page_alerts(data, skill)
elif beach in data and view == "timeline":
    page_timeline(beach, data, skill)
elif beach in data and view == "detail":
    page_detail(beach, data, skill)
else:
    page_beaches(data, skill)

st.caption("Validated at Matara only; other beaches reuse the Matara model and are extensions. "
           "Hazard levels are a proxy built from measured wave conditions. Not for emergency decisions.")
