"""Streamlit front end for operators.

Run locally:  streamlit run streamlit_app.py
"""
import math
import textwrap

import streamlit as st

from manufacturing.config import CATEGORIES, NUMERIC_SPECS
from manufacturing.predictor import ModelNotTrainedError, load_bundle, predict_one

st.set_page_config(page_title="Machine Output Predictor", page_icon="🏭", layout="wide",
                   initial_sidebar_state="collapsed")

# Level -> (main colour, soft background, advice)
LEVEL_STYLE = {
    "Low": ("#d64545", "#fdecec", "Below normal output. Check cycle settings, machine condition and operator assignment."),
    "Medium": ("#d18b0f", "#fff4dc", "Typical output for this plant."),
    "High": ("#1f9d63", "#e3f6ec", "Strong output. These settings are worth reusing."),
}


def html(markup: str) -> None:
    """Render raw HTML. Lines are flattened so Markdown never treats them as code blocks."""
    st.markdown("".join(line.strip() for line in textwrap.dedent(markup).splitlines()), unsafe_allow_html=True)


html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp, button, input, textarea, select {
  font-family: 'Inter', -apple-system, 'Segoe UI', Roboto, sans-serif !important;
}
.stApp {
  background:
    radial-gradient(1100px 500px at 0% -10%, #dbe8ff 0%, rgba(219,232,255,0) 60%),
    radial-gradient(900px 500px at 100% 0%, #d9f3f1 0%, rgba(217,243,241,0) 55%),
    #f4f7fb;
}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {display: none;}
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px;}

/* ---------- hero ---------- */
.hero {position: relative; overflow: hidden; border-radius: 22px; padding: 2rem 2.2rem 1.7rem;
  background: linear-gradient(125deg, #0b1f3f 0%, #143a6b 45%, #1b6c8f 100%); color: #fff;
  box-shadow: 0 18px 40px -18px rgba(11,31,63,.55); margin-bottom: 1.6rem;}
.hero::before, .hero::after {content: ""; position: absolute; border-radius: 50%;}
.hero::before {width: 380px; height: 380px; right: -90px; top: -170px;
  background: radial-gradient(circle, rgba(94,200,229,.35), rgba(94,200,229,0) 70%);}
.hero::after {width: 260px; height: 260px; right: 220px; bottom: -190px;
  background: radial-gradient(circle, rgba(129,140,248,.30), rgba(129,140,248,0) 70%);}
.eyebrow {display: inline-block; font-size: .74rem; font-weight: 600; letter-spacing: .12em; text-transform: uppercase;
  color: #bfe3f2; background: rgba(255,255,255,.09); border: 1px solid rgba(255,255,255,.16);
  padding: .3rem .75rem; border-radius: 999px; margin-bottom: .9rem;}
.hero h1 {color: #fff; font-size: 2.05rem; font-weight: 800; letter-spacing: -.02em; margin: 0; padding: 0; line-height: 1.2;}
.hero p.sub {color: #c9d8ec; font-size: 1.02rem; margin: .45rem 0 1.3rem; max-width: 720px;}
.chips {display: flex; flex-wrap: wrap; gap: .7rem; position: relative; z-index: 1;}
.chip {background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.14); border-radius: 14px;
  padding: .55rem .95rem; min-width: 128px; backdrop-filter: blur(4px);}
.chip b {display: block; font-size: 1.2rem; font-weight: 700; color: #fff;}
.chip span {font-size: .74rem; color: #a9c1dc; letter-spacing: .02em;}

/* ---------- form cards ---------- */
[data-testid="stForm"] {border: none; padding: 0;}
[class*="st-key-card"] {
  background: #ffffff; border: 1px solid #e6ebf3 !important; border-radius: 18px !important;
  box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 8px 24px -12px rgba(16,24,40,.12);
}
.card-head {display: flex; align-items: center; gap: .8rem; margin: .1rem 0 .35rem;}
.step {flex: none; width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center;
  font-weight: 700; font-size: .95rem; color: #fff; background: linear-gradient(135deg, #1b6c8f, #143a6b);
  box-shadow: 0 6px 14px -6px rgba(20,58,107,.6);}
.card-head .t {font-weight: 700; color: #10213d; font-size: 1.02rem; line-height: 1.2;}
.card-head .d {font-size: .8rem; color: #6b7a90;}
[data-testid="stWidgetLabel"] p {font-size: .82rem !important; font-weight: 500; color: #43526b;}
[data-baseweb="input"], [data-baseweb="select"] > div {border-radius: 10px !important; background: #f7f9fc !important;
  border-color: #e1e7f0 !important;}
[data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within {border-color: #1b6c8f !important;
  box-shadow: 0 0 0 3px rgba(27,108,143,.15);}
[data-baseweb="input"] input {background: transparent !important; font-weight: 500;}
[data-testid="stNumberInputStepUp"], [data-testid="stNumberInputStepDown"] {background: transparent !important;}

/* ---------- button ---------- */
[data-testid="stFormSubmitButton"] button {height: 3.2rem; border: none; border-radius: 14px; font-weight: 700;
  font-size: 1.02rem; letter-spacing: .01em; color: #fff;
  background: linear-gradient(120deg, #143a6b 0%, #1b6c8f 100%);
  box-shadow: 0 12px 24px -12px rgba(20,58,107,.75); transition: transform .15s ease, box-shadow .15s ease;}
[data-testid="stFormSubmitButton"] button:hover {transform: translateY(-1px); color: #fff;
  box-shadow: 0 16px 28px -12px rgba(20,58,107,.85);}
[data-testid="stFormSubmitButton"] button p {font-weight: 700; font-size: 1.02rem;}

/* ---------- result column ---------- */
[class*="st-key-result"] {position: sticky; top: 1.2rem;}
.panel {background: #fff; border: 1px solid #e6ebf3; border-radius: 20px; padding: 1.4rem 1.5rem;
  box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 14px 34px -16px rgba(16,24,40,.18); animation: rise .35s ease;}
@keyframes rise {from {opacity: 0; transform: translateY(6px);} to {opacity: 1; transform: none;}}
.panel .label {color: #6b7a90; font-size: .76rem; font-weight: 600; text-transform: uppercase; letter-spacing: .1em;}
.gauge-wrap {position: relative; width: 100%; max-width: 320px; margin: .4rem auto 0;}
.gauge-wrap svg {width: 100%; height: auto; display: block;}
.readout {text-align: center; margin-top: -3.9rem; position: relative;}
.readout .v {font-size: 2.7rem; font-weight: 800; color: #0b1f3f; letter-spacing: -.03em; line-height: 1;}
.readout .u {font-size: .9rem; color: #6b7a90; margin-top: .2rem;}
.badge {display: inline-flex; align-items: center; gap: .4rem; padding: .32rem .85rem; border-radius: 999px;
  font-weight: 700; font-size: .86rem; margin-top: .8rem;}
.badge i {width: 8px; height: 8px; border-radius: 50%; display: inline-block;}
.advice {margin: 1rem 0 0; padding: .8rem .95rem; border-radius: 12px; font-size: .92rem; color: #24324a;}
.legend {display: flex; gap: .5rem; margin-top: 1rem;}
.legend div {flex: 1; border-radius: 10px; padding: .45rem .55rem; background: #f6f8fb; font-size: .74rem; color: #5b6b82;}
.legend b {display: block; font-size: .8rem; color: #10213d;}
.legend .on {outline: 2px solid currentColor; background: #fff;}
.note {font-size: .8rem; color: #6b7a90; margin-top: .9rem; text-align: center;}
.derived {display: grid; grid-template-columns: 1fr 1fr; gap: .7rem; margin-bottom: 1rem;}
.derived div {background: #fff; border: 1px solid #e6ebf3; border-radius: 14px; padding: .7rem .9rem;
  box-shadow: 0 6px 18px -14px rgba(16,24,40,.25);}
.derived span {display: block; font-size: .72rem; color: #6b7a90; font-weight: 600; text-transform: uppercase; letter-spacing: .06em;}
.derived b {font-size: 1.25rem; color: #0b1f3f;}
.derived small {color: #6b7a90; font-size: .78rem;}
.empty {text-align: center; padding: 2.2rem 1.5rem;}
.empty .ico {width: 64px; height: 64px; margin: 0 auto 1rem; border-radius: 18px; display: grid; place-items: center;
  font-size: 1.9rem; background: linear-gradient(135deg, #e3eefc, #dff4f2);}
.empty h4 {margin: 0 0 .35rem; color: #10213d; font-weight: 700; padding: 0;}
.empty p {margin: 0; color: #6b7a90; font-size: .92rem;}
.foot {text-align: center; color: #8a97ab; font-size: .78rem; margin-top: 2rem;}
@media (max-width: 640px) {.hero {padding: 1.5rem 1.3rem;} .hero h1 {font-size: 1.55rem;} .chip {min-width: 0; flex: 1 1 40%;}}
</style>
""")

try:
    bundle = load_bundle()
except ModelNotTrainedError as exc:
    st.error(f"{exc}")
    st.stop()
except Exception as exc:  # corrupted file, version mismatch, ...
    st.error(f"The model could not be loaded: {exc}. Re-create it with `python train.py`.")
    st.stop()

metrics = bundle["test_metrics"]
low_max, medium_max = bundle["level_thresholds"]
out_min, out_max = bundle["target_range"]

html(f"""
<div class="hero">
  <div class="eyebrow">Injection molding · Linear regression</div>
  <h1>Manufacturing Equipment Output Predictor</h1>
  <p class="sub">Enter a machine's operating parameters to predict its hourly output in parts per hour.</p>
  <div class="chips">
    <div class="chip"><b>{bundle['model_name']}</b><span>Model, chosen by 5-fold CV</span></div>
    <div class="chip"><b>{metrics['R2']:.3f}</b><span>R² on unseen test data</span></div>
    <div class="chip"><b>± {metrics['RMSE']:.2f}</b><span>RMSE, parts/hour</span></div>
    <div class="chip"><b>± {metrics['MAE']:.2f}</b><span>MAE, parts/hour</span></div>
  </div>
</div>
""")


def card_head(step: int, title: str, desc: str) -> None:
    html(f'<div class="card-head"><div class="step">{step}</div>'
         f'<div><div class="t">{title}</div><div class="d">{desc}</div></div></div>')


def num(name: str, short: str | None = None):
    label, unit, lo, hi, default, step = NUMERIC_SPECS[name]
    full_label, label = label, short or label
    decimals = {0.001: 3, 0.1: 1, 0.5: 1}.get(step, 0)
    return st.number_input(f"{label} ({unit})", min_value=lo, max_value=hi, value=default, step=step,
                           format=f"%.{decimals}f", help=f"{full_label}. Allowed range: {lo} – {hi} {unit}", key=name)


def arc(t0: float, t1: float, r: float = 80, cx: float = 100, cy: float = 100) -> str:
    """SVG path for the part of a top semicircle between fractions t0 and t1 (0 = left, 1 = right)."""
    a0, a1 = math.pi * (1 - t0), math.pi * (1 - t1)
    x0, y0 = cx + r * math.cos(a0), cy - r * math.sin(a0)
    x1, y1 = cx + r * math.cos(a1), cy - r * math.sin(a1)
    return f"M {x0:.2f} {y0:.2f} A {r} {r} 0 0 1 {x1:.2f} {y1:.2f}"


def gauge_svg(value: float, color: str) -> str:
    span = out_max - out_min
    t_low, t_med = (low_max - out_min) / span, (medium_max - out_min) / span
    t = min(max((value - out_min) / span, 0), 1)
    a = math.pi * (1 - t)
    mx, my = 100 + 80 * math.cos(a), 100 - 80 * math.sin(a)
    gap = 0.008
    return (
        '<svg viewBox="0 0 200 128" xmlns="http://www.w3.org/2000/svg">'
        f'<path d="{arc(0, 1)}" stroke="#eef2f7" stroke-width="18" fill="none"/>'
        f'<path d="{arc(0, t_low - gap)}" stroke="#f6b4b4" stroke-width="14" fill="none"/>'
        f'<path d="{arc(t_low + gap, t_med - gap)}" stroke="#f8d78f" stroke-width="14" fill="none"/>'
        f'<path d="{arc(t_med + gap, 1)}" stroke="#a6dfc2" stroke-width="14" fill="none"/>'
        f'<circle cx="{mx:.2f}" cy="{my:.2f}" r="11" fill="#fff" stroke="{color}" stroke-width="4"/>'
        f'<circle cx="{mx:.2f}" cy="{my:.2f}" r="4" fill="{color}"/>'
        f'<text x="20" y="126" text-anchor="middle" font-size="9" fill="#8a97ab">{out_min:.0f}</text>'
        f'<text x="180" y="126" font-size="9" fill="#8a97ab" text-anchor="middle">{out_max:.0f}</text>'
        '</svg>'
    )


values: dict = {}
form_col, result_col = st.columns([1.6, 1], gap="large")

with form_col:
    with st.form("inputs", border=False):
        with st.container(border=True, key="card1"):
            card_head(1, "Process parameters", "Injection settings and cycle timing")
            c1, c2 = st.columns(2)
            with c1:
                values["Injection_Temperature"] = num("Injection_Temperature")
                values["Cycle_Time"] = num("Cycle_Time")
            with c2:
                values["Injection_Pressure"] = num("Injection_Pressure")
                values["Cooling_Time"] = num("Cooling_Time")

        with st.container(border=True, key="card2"):
            card_head(2, "Material & environment", "Raw material and shop-floor conditions")
            c1, c2, c3 = st.columns(3)
            with c1:
                values["Material_Viscosity"] = num("Material_Viscosity", "Viscosity")
            with c2:
                values["Ambient_Temperature"] = num("Ambient_Temperature", "Ambient Temp.")
            with c3:
                values["Material_Grade"] = st.selectbox("Material Grade", CATEGORIES["Material_Grade"], index=1)

        with st.container(border=True, key="card3"):
            card_head(3, "Machine & operator", "Equipment condition and who runs it")
            c1, c2, c3 = st.columns(3)
            with c1:
                values["Machine_Type"] = st.selectbox("Machine Type", CATEGORIES["Machine_Type"])
                values["Machine_Age"] = num("Machine_Age")
            with c2:
                values["Operator_Experience"] = num("Operator_Experience", "Operator Exp.")
                values["Maintenance_Hours"] = num("Maintenance_Hours", "Maintenance")
            with c3:
                values["Efficiency_Score"] = num("Efficiency_Score", "Efficiency")
                values["Machine_Utilization"] = num("Machine_Utilization", "Utilization")

        with st.container(border=True, key="card4"):
            card_head(4, "Schedule", "When the machine-hour takes place")
            c1, c2, c3 = st.columns(3)
            with c1:
                values["Shift"] = st.selectbox("Shift", CATEGORIES["Shift"])
            with c2:
                values["Day_of_Week"] = st.selectbox("Day of Week", CATEGORIES["Day_of_Week"], index=4)
            with c3:
                values["Hour"] = st.number_input("Hour of Day (0–23)", min_value=0, max_value=23, value=8, step=1)

        submitted = st.form_submit_button("Predict parts per hour  →", type="primary", width="stretch")

with result_col, st.container(key="result"):
    ratio = values["Injection_Temperature"] / values["Injection_Pressure"]
    total = values["Cycle_Time"] + values["Cooling_Time"]
    html(f"""
    <div class="derived">
      <div><span>Temp / pressure</span><b>{ratio:.3f}</b><small> ratio</small></div>
      <div><span>Total cycle</span><b>{total:.1f}</b><small> s (cycle + cooling)</small></div>
    </div>
    """)

    if not submitted:
        html("""
        <div class="panel empty">
          <div class="ico">🏭</div>
          <h4>Ready when you are</h4>
          <p>Fill in the four sections, then press <b>Predict parts per hour</b> to see the expected output.</p>
        </div>
        """)
    else:
        try:
            result = predict_one(values)
        except Exception as exc:
            result = None
            st.error(f"Prediction failed: {exc}")
        if result:
            value, level = result["predicted_parts_per_hour"], result["performance_level"]
            color, bg, advice = LEVEL_STYLE[level]
            legend = "".join(
                f'<div class="{"on" if lvl == level else ""}" style="color:{LEVEL_STYLE[lvl][0]}">'
                f'<b>{lvl}</b>{rng}</div>'
                for lvl, rng in [("Low", f"&lt; {low_max:.1f}"), ("Medium", f"{low_max:.1f} – {medium_max:.1f}"),
                                 ("High", f"≥ {medium_max:.1f}")]
            )
            html(f"""
            <div class="panel">
              <div class="label">Predicted output</div>
              <div class="gauge-wrap">{gauge_svg(value, color)}</div>
              <div class="readout">
                <div class="v">{value:.1f}</div>
                <div class="u">parts per hour</div>
                <span class="badge" style="color:{color}; background:{bg}"><i style="background:{color}"></i>{level} performance</span>
              </div>
              <div class="advice" style="background:{bg}">{advice}</div>
              <div class="legend">{legend}</div>
              <div class="note">Typical error of this model: ± {metrics['MAE']:.1f} parts/hour (MAE)</div>
            </div>
            """)

html(f'<div class="foot">Linear regression model ({bundle["model_name"]}) trained on 1,000 hourly machine records.</div>')
