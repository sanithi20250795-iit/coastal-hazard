"""CoastalSafe dashboard.  Run from the project root:  streamlit run app/dashboard.py

Screens: 1 Login, 2 Dashboard (map + overview), 3 Beach detail, 4 48-hour timeline, 5 Alerts.
The login is a DEMO (any email + password is accepted). It does not protect anything.
"""
import inspect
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

def stretch(fn):
    """Full-width widget argument that works on old and new Streamlit versions."""
    return {"width": "stretch"} if "width" in inspect.signature(fn).parameters else {"use_container_width": True}


COLORS = {0: "#2e9e5b", 1: "#f0a500", 2: "#d64545"}
BADGE = {0: ("#e3f4ea", "#1d6b3d"), 1: ("#fdf1d6", "#7a5600"), 2: ("#fbe3e3", "#9b2c2c")}
CELL = {0: ("#cfeedb", "#1d6b3d"), 1: ("#fbe3a1", "#7a5600"), 2: ("#ef8d8d", "#7d1f1f")}
LABEL = {0: "Low", 1: "Moderate", 2: "High"}
ICON = {0: "✅", 1: "⚠️", 2: "🔺"}

CSS = """
<style>
footer, .stDeployButton {visibility:hidden; height:0}
.block-container {padding-top:3.2rem; max-width:1250px}
.cs-brand {font-size:1.6rem; font-weight:700; color:#1b3a5c; letter-spacing:-0.5px}
.cs-sub {color:#5b6b7c; font-size:0.9rem}
.cs-card {border:1px solid #d9e2ec; border-radius:10px; padding:14px 16px; background:#fff; margin-bottom:10px; color:#1b3a5c}
.cs-title {font-weight:700; color:#1b3a5c; margin-bottom:6px}
.cs-badge {display:inline-block; padding:2px 10px; border-radius:6px; font-size:0.82rem; font-weight:600}
.cs-dot {display:inline-block; width:12px; height:12px; border-radius:50%; margin-right:8px}
.cs-tag {font-size:0.72rem; color:#8a6d1f; background:#fff6dd; border-radius:4px; padding:1px 6px; margin-left:6px}
.cs-metric {border:1px solid #d9e2ec; border-radius:10px; padding:10px 12px; background:#fff; height:100%}
.cs-metric .l {color:#5b6b7c; font-size:0.8rem}
.cs-metric .v {font-size:1.5rem; font-weight:700; color:#1b3a5c}
.cs-metric .s {color:#5b6b7c; font-size:0.8rem}
.cs-level {border-radius:10px; padding:14px 16px; border-left:8px solid}
.cs-hero {height:150px; border-radius:10px; position:relative; overflow:hidden; margin-bottom:12px;
  background:linear-gradient(180deg,#bfe3f5 0%,#7cc4e6 45%,#2f8fc0 62%,#e9d9b0 62%,#f3e7c4 100%)}
.cs-hero span {position:absolute; left:18px; bottom:12px; color:#fff; font-weight:700; font-size:1.3rem;
  text-shadow:0 1px 4px rgba(0,0,0,.45)}
.cs-alert {display:flex; gap:12px; align-items:flex-start; border:1px solid #d9e2ec; border-radius:10px;
  padding:12px 14px; margin-bottom:10px; background:#fff; color:#1b3a5c}
.cs-alert .ic {font-size:1.4rem}
.cs-alert .when {margin-left:auto; color:#5b6b7c; font-size:0.8rem; white-space:nowrap; text-align:right}
.cs-factor {padding:3px 0}
.cs-reco {border:1px solid #cfe0f1; background:#eef5fc; border-radius:10px; padding:12px 14px; color:#1b3a5c}
.tl-wrap {overflow-x:auto; border:1px solid #d9e2ec; border-radius:10px; background:#fff}
table.tl {border-collapse:collapse; width:100%; font-size:0.85rem; color:#1b3a5c}
table.tl th, table.tl td {padding:6px 8px; text-align:center; border-bottom:1px solid #eef2f6; white-space:nowrap}
table.tl th.day {background:#f3f7fb; color:#1b3a5c; border-left:1px solid #d9e2ec}
table.tl td.rl {text-align:left; font-weight:600; color:#1b3a5c; position:sticky; left:0; background:#fff}
.hz {border-radius:5px; padding:4px 6px; font-weight:600; font-size:0.78rem}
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


# ----------------------------------------------------------------------------- helpers
def badge(level, text=None):
    bg, fg = BADGE[level]
    return f"<span class='cs-badge' style='background:{bg};color:{fg}'>{text or LABEL[level]}</span>"


def num(x, fmt="{:.1f}"):
    return "–" if x is None or pd.isna(x) else fmt.format(x)


def compass(deg):
    if deg is None or pd.isna(deg):
        return ""
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int((deg + 22.5) // 45) % 8]


def top_level(df, skill, hours=24):
    return int(df[f"level_{skill}"].head(hours).max())


def top_window(df, skill, hours=24):
    """First unbroken run of the highest level in the next `hours` hours -> (start, end) or None."""
    d = df.head(hours)
    lvl = d[f"level_{skill}"].to_numpy()
    top = lvl.max()
    if top == 0:
        return None
    start = int(np.argmax(lvl == top))
    end = start
    while end + 1 < len(lvl) and lvl[end + 1] == top:
        end += 1
    return d["time_local"].iloc[start], d["time_local"].iloc[end] + pd.Timedelta(hours=1)


def elevated_window(df, skill, hours=24):
    """First unbroken run of any elevated level (MODERATE or HIGH) -> (start, end) or None."""
    d = df.head(hours)
    mask = d[f"level_{skill}"].to_numpy() > 0
    if not mask.any():
        return None
    start = int(np.argmax(mask))
    end = start
    while end + 1 < len(mask) and mask[end + 1]:
        end += 1
    return d["time_local"].iloc[start], d["time_local"].iloc[end] + pd.Timedelta(hours=1)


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


def metric(label, value, sub=""):
    return f"<div class='cs-metric'><div class='l'>{label}</div><div class='v'>{value}</div><div class='s'>{sub}&nbsp;</div></div>"


def factor_icon(text):
    t = text.lower()
    if "wind" in t:
        return "💨"
    if "tide" in t:
        return "🌙"
    return "🌊"


def recommendation(level, skill, win):
    s = f"{skill.capitalize()}s"
    if level == 0:
        return f"Conditions look suitable for {skill}s over the next 24 hours. Keep an eye on changes."
    if level == 1:
        return f"Take extra care. {s} should avoid {win_text(win)} or choose a more sheltered spot."
    return f"Not recommended for {s} between {win_text(win)}. Stay out of the water or wait for conditions to ease."


# ----------------------------------------------------------------------------- 1. login
def page_login():
    _, mid, _ = st.columns([1, 4, 1])
    with mid, st.container(border=True):
        left, right = st.columns(2)
        with left:
            st.markdown("<div style='height:30px'></div><div class='cs-brand' style='font-size:2.2rem'>🌊 CoastalSafe</div>"
                        "<div class='cs-sub'>Local data. Safer seas.</div><br>"
                        "<p>Accurate coastal hazard forecasts for a safer tomorrow.</p>"
                        "<p>🌊 &nbsp;Locally corrected forecasts<br>"
                        "🛡️ &nbsp;Hazard level by skill level<br>"
                        "📍 &nbsp;Validated at Matara, extended to nearby beaches</p>", unsafe_allow_html=True)
        with right:
            st.markdown("### Welcome back")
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
    c1, c2, c3 = st.columns([2, 3, 2])
    c1.markdown("<div class='cs-brand'>🌊 CoastalSafe</div>", unsafe_allow_html=True)
    with c2:
        st.radio("Navigation", ["Dashboard", "Beaches", "Alerts"], horizontal=True, key="nav",
                 label_visibility="collapsed", on_change=nav_changed)
    with c3:
        a, b = st.columns([3, 2])
        a.markdown(f"<div style='text-align:right;padding-top:6px'>👤 {st.session_state.user}</div>", unsafe_allow_html=True)
        b.button("Log out", on_click=logout, **stretch(st.button))
    return st.radio("Skill level", [s.capitalize() for s in SKILLS], horizontal=True, key="skill_label").lower()


# ----------------------------------------------------------------------------- 2. dashboard
def map_figure(data, skill):
    pos = {"Matara": "top center", "Weligama": "top center", "Midigama": "bottom center", "Hikkaduwa": "top center"}
    traces = []
    for spot, (df, _, err) in data.items():
        if df is None:
            color, hover = "#8896a5", f"{spot}: unavailable"
        else:
            lv = top_level(df, skill)
            color, hover = COLORS[lv], f"{spot}: {LABEL[lv]} (next 24 h)"
        traces.append(dict(lat=[SPOTS[spot]["lat"]], lon=[SPOTS[spot]["lon"]], mode="markers+text", text=[spot],
                           textposition=pos.get(spot, "top center"), hovertext=[hover], hoverinfo="text",
                           marker=dict(size=20, color=color)))
    center, zoom = dict(lat=6.02, lon=80.33), 8.6
    if hasattr(go, "Scattermap"):
        fig = go.Figure([go.Scattermap(**t) for t in traces])
        fig.update_layout(map=dict(style="open-street-map", center=center, zoom=zoom))
    else:
        fig = go.Figure([go.Scattermapbox(**t) for t in traces])
        fig.update_layout(mapbox=dict(style="open-street-map", center=center, zoom=zoom))
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=0, b=0), showlegend=False)
    return fig


def page_dashboard(data, skill):
    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(map_figure(data, skill), **stretch(st.plotly_chart))
        c1, c2, c3 = st.columns(3)
        c1.markdown("<div class='cs-card'><div class='cs-title'>🕐 Next 24h</div>Check the detailed forecast for each beach.</div>", unsafe_allow_html=True)
        c2.markdown("<div class='cs-card'><div class='cs-title'>🧑 Risk by skill level</div>Beginner / Intermediate / Advanced.</div>", unsafe_allow_html=True)
        c3.markdown("<div class='cs-card'><div class='cs-title'>📅 Plan with confidence</div>Local buoy data, not just global models.</div>", unsafe_allow_html=True)
    with right:
        with st.container(border=True):
            st.markdown("<div class='cs-title'>Beach Hazard Overview</div>", unsafe_allow_html=True)
            st.caption(f"Highest level in the next 24 h for {skill}s")
            for spot, (df, _, err) in data.items():
                a, b, c = st.columns([5, 3, 1])
                tag = "" if SPOTS[spot]["validated"] else "<span class='cs-tag'>not validated</span>"
                if df is None:
                    a.markdown(f"<span class='cs-dot' style='background:#8896a5'></span>{spot}", unsafe_allow_html=True)
                    b.caption("unavailable")
                    continue
                lv = top_level(df, skill)
                a.markdown(f"<span class='cs-dot' style='background:{COLORS[lv]}'></span><b>{spot}</b>{tag}", unsafe_allow_html=True)
                b.markdown(badge(lv, f"{ICON[lv]} {LABEL[lv]}"), unsafe_allow_html=True)
                c.button("›", key=f"open_{spot}", on_click=open_beach, args=(spot,))


# ----------------------------------------------------------------------------- 3. beach detail
def page_detail(spot, data, skill):
    df, meta, err = data[spot]
    top = st.columns([1, 4, 1])
    top[0].button("‹ Back", key="back_list", on_click=nav_changed)
    top[1].markdown(f"<h3 style='text-align:center;margin:0'>{spot} Beach</h3>", unsafe_allow_html=True)
    if df is None:
        st.error(f"Forecast unavailable for {spot}: {err}")
        return
    st.markdown(f"<div class='cs-hero'></div>", unsafe_allow_html=True)

    lv = top_level(df, skill)
    bg, fg = BADGE[lv]
    d24 = df.head(24)
    now = df.iloc[0]
    c1, c2 = st.columns([3, 2])
    c1.markdown(f"<div class='cs-level' style='background:{bg};border-color:{COLORS[lv]}'>"
                f"<b style='font-size:1.3rem;color:{fg}'>{ICON[lv]} {LABEL[lv]} Hazard</b><br>"
                f"<span style='color:{fg}'>for {skill.capitalize()}s</span></div>", unsafe_allow_html=True)
    ew, pw = elevated_window(df, skill), top_window(df, skill)
    if ew is None:
        nxt = "No elevated risk expected."
    else:
        nxt = f"{win_text(ew)}<br><span class='cs-sub'>(peak risk: {win_text(pw)})</span>"
    c2.markdown(f"<div class='cs-card' style='margin:0'><div class='cs-sub'>Next 24 hours</div>{nxt}</div>", unsafe_allow_html=True)
    st.write("")

    m = st.columns(4)
    m[0].markdown(metric("Wave Height", f"{num(now['hs_corr'])} m",
                         f"({num(d24['hs_corr'].min())} – {num(d24['hs_corr'].max())} m)"), unsafe_allow_html=True)
    m[1].markdown(metric("Wave Period", f"{num(now['tm_corr'], '{:.0f}')} s",
                         f"({num(d24['tm_corr'].min(), '{:.0f}')} – {num(d24['tm_corr'].max(), '{:.0f}')} s)"), unsafe_allow_html=True)
    wdir = compass(now.get("f_winddir"))
    m[2].markdown(metric("Wind Speed", f"{num(now['wind_corr'] * 3.6, '{:.0f}')} km/h", f"({wdir})" if wdir else ""),
                  unsafe_allow_html=True)
    rising = now["tide_rate"] > 0
    nh = next_high_tide(d24)
    m[3].markdown(metric("Tide", "Rising" if rising else "Falling", f"High at {nh:%H:%M}" if nh is not None else ""),
                  unsafe_allow_html=True)

    st.write("")
    st.markdown("**Key Factors**")
    peak_pool = d24[d24[f"level_{skill}"] == lv]
    peak = peak_pool.loc[peak_pool["hs_corr"].idxmax()] if len(peak_pool) else d24.iloc[0]
    items = [x for x in str(peak[f"drivers_{skill}"] or "").split("; ") if x] or ["no single dominant factor"]
    for it in items:
        st.markdown(f"<div class='cs-factor'>{factor_icon(it)} &nbsp;{it[0].upper() + it[1:]}</div>", unsafe_allow_html=True)

    st.write("")
    extra = "" if SPOTS[spot]["validated"] else \
        "<br><span class='cs-sub'>This beach uses the Matara model on its own forecast (extension, not validated).</span>"
    st.markdown(f"<div class='cs-reco'><b>💡 Recommendation</b><br>{recommendation(lv, skill, pw)}{extra}</div>", unsafe_allow_html=True)
    st.write("")
    b1, b2 = st.columns(2)
    b1.button("View 48-hour forecast", type="primary", **stretch(st.button), on_click=open_beach, args=(spot, "timeline"))
    b2.download_button("Download daily summary", live.summary_text(df, skill, meta), file_name=f"{spot.lower()}_summary.txt",
                       **stretch(st.download_button))


# ----------------------------------------------------------------------------- 4. timeline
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
        lab = f"{'Today' if n == 0 else 'Tomorrow' if n == 1 else t.strftime('%a')} – {t:%d %b}"
        if days and days[-1][0] == lab:
            days[-1][1] += 1
        else:
            days.append([lab, 1])

    h = "<div class='tl-wrap'><table class='tl'>"
    h += "<tr><th></th>" + "".join(f"<th colspan='{n}' class='day'>{lab}</th>" for lab, n in days) + "</tr>"
    h += "<tr><th></th>" + "".join(f"<th>{t:%H:%M}</th>" for t in t0) + "</tr>"
    for s in skills:
        name = "Hazard Level" if len(skills) == 1 else f"Hazard – {s.capitalize()}"
        cells = "".join(f"<td><div class='hz' style='background:{CELL[v][0]};color:{CELL[v][1]}'>{LABEL[v]}</div></td>" for v in lv[s])
        h += f"<tr><td class='rl'>{name}</td>{cells}</tr>"
    h += "<tr><td class='rl'>Wave Height (m)</td>" + "".join(f"<td>{num(v)}</td>" for v in hs) + "</tr>"
    h += "<tr><td class='rl'>Wave Period (s)</td>" + "".join(f"<td>{num(v, '{:.0f}')}</td>" for v in tm) + "</tr>"
    h += "<tr><td class='rl'>Wind (km/h)</td>" + "".join(f"<td>{num(v, '{:.0f}')}</td>" for v in wind) + "</tr>"
    return h + "</table></div>"


def page_timeline(spot, data, skill):
    df, meta, err = data[spot]
    top = st.columns([1, 4, 1])
    top[0].button("‹ Back", key="back_detail", on_click=open_beach, args=(spot, "detail"))
    top[1].markdown(f"<h3 style='text-align:center;margin:0'>{spot} Beach – 48 Hour Forecast</h3>", unsafe_allow_html=True)
    if df is None:
        st.error(f"Forecast unavailable for {spot}: {err}")
        return
    options = ["All Skill Levels", "Beginner", "Intermediate", "Advanced"]
    which = st.radio("Skill level", options, index=SKILLS.index(skill) + 1, horizontal=True, key="tl_skill", label_visibility="collapsed")
    st.markdown(timeline_html(df, which), unsafe_allow_html=True)
    st.caption("ⓘ Values are corrected using local buoy measurements. Each 3-hour column shows the highest hazard level in that block. "
               "Forecast accuracy may vary.")


# ----------------------------------------------------------------------------- beaches list
def page_beaches(data, skill):
    st.markdown("#### Beaches")
    cols = st.columns(2)
    for i, (spot, (df, _, err)) in enumerate(data.items()):
        with cols[i % 2], st.container(border=True):
            tag = "" if SPOTS[spot]["validated"] else "<span class='cs-tag'>not validated</span>"
            st.markdown(f"<div class='cs-title'>{spot}{tag}</div>", unsafe_allow_html=True)
            if df is None:
                st.caption("Forecast unavailable")
                continue
            lv = top_level(df, skill)
            d24 = df.head(24)
            st.markdown(f"{badge(lv, f'{ICON[lv]} {LABEL[lv]} for {skill}s')} &nbsp; "
                        f"<span class='cs-sub'>Waves up to {num(d24['hs_corr'].max())} m</span>", unsafe_allow_html=True)
            st.button("View details", key=f"det_{spot}", on_click=open_beach, args=(spot,))


# ----------------------------------------------------------------------------- 5. alerts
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
            items.append((0, "🔺", f"High Hazard – {spot}", f"Large waves (up to {num(hmax)} m) expected from {win_text(w).replace(' – ', ' to ')}. "
                          f"Not suitable for {skill}s.", when, 2))
        elif top == 1:
            items.append((1, "⚠️", f"Moderate Hazard – {spot}", f"Wave height up to {num(hmax)} m between {win_text(w).replace(' – ', ' and ')} "
                          f"will exceed the comfortable range for {skill}s.", when, 1))
        if lvl.iloc[0] > 0 and (lvl == 0).any():
            t = df["time_local"].iloc[int(np.argmax((lvl == 0).to_numpy()))]
            items.append((3, "✅", f"Conditions Improving – {spot}", f"Hazard level reduced to Low from {t:%H:%M}.", when, 0))
        if meta["mode"] != "live":
            items.append((2, "⚠️", f"Forecast source unreachable – {spot}",
                          f"Showing the last stored forecast ({meta['age_hours']} h old, mode: {meta['mode']}).", when, None))
    if first_meta:
        stamp = pd.Timestamp(first_meta["fetched_at_utc"]).tz_convert(LOCAL_TZ)
        items.append((2, "ℹ️", "Forecast Update", f"Forecast refreshed {first_meta['age_hours']} h ago and corrected with the "
                      "Matara buoy model.", f"{stamp:%a, %H:%M}", None))
    return sorted(items, key=lambda x: x[0])


def page_alerts(data, skill):
    st.markdown("#### Alerts & Notifications")
    items = build_alerts(data, skill)
    if not items:
        st.info("No alerts right now.")
    for _, icon, title, text, when, lv in items:
        b = badge(lv) if lv is not None else "<span class='cs-badge' style='background:#e3effb;color:#1f5a99'>Info</span>"
        st.markdown(f"<div class='cs-alert'><div class='ic'>{icon}</div><div><b>{title}</b><br>"
                    f"<span class='cs-sub'>{text}</span></div><div class='when'>{when}<br>{b}</div></div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- app
if not st.session_state.logged_in:
    page_login()
    st.stop()

skill = header()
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
