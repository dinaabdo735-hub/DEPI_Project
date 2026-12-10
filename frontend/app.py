"""Credit Risk Predictor: a Streamlit front end (prediction page + data dashboard) for the Prediction API.

Run:   streamlit run app.py
The API address is detected automatically (tries ports 8000 and 9000 on this computer).
You can also set it in the sidebar or with the API_URL environment variable.
"""
import json
import math
import os

import requests
import streamlit as st

from dashboard import render_dashboard
from model_page import render_model_page

CANDIDATE_URLS = ["http://127.0.0.1:8000", "http://127.0.0.1:9000"]

HOME = {"RENT": "Rent", "OWN": "Own", "MORTGAGE": "Mortgage", "OTHER": "Other"}
INTENT = {
    "EDUCATION": "Education", "MEDICAL": "Medical", "VENTURE": "Business venture",
    "PERSONAL": "Personal", "DEBTCONSOLIDATION": "Debt consolidation",
    "HOMEIMPROVEMENT": "Home improvement",
}

DEFAULTS = dict(
    age=30, income=50000, home="RENT", emp=3.0, hist=4, default_on_file="N",
    intent="PERSONAL", grade="B", amount=10000, rate=11.5,
)
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp {font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;}
.stApp {
  background:
    radial-gradient(900px 500px at 8% -8%, rgba(99,102,241,.35), transparent 60%),
    radial-gradient(800px 500px at 100% 0%, rgba(219,39,119,.22), transparent 55%),
    #0b1220;
}
#MainMenu, footer, .stDeployButton, [data-testid="stToolbar"], [data-testid="stDecoration"] {display: none !important;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 960px; padding-top: 2.2rem; padding-bottom: 3rem;}

.hero {position: relative; overflow: hidden; padding: 38px 40px; border-radius: 26px; margin-bottom: 26px; color: #fff;
  background: linear-gradient(125deg, #4f46e5 0%, #7c3aed 55%, #db2777 100%);
  box-shadow: 0 24px 70px rgba(79,70,229,.40);}
.hero:before {content: ""; position: absolute; right: -70px; top: -90px; width: 300px; height: 300px; border-radius: 50%;
  background: rgba(255,255,255,.10);}
.hero:after {content: ""; position: absolute; right: 90px; bottom: -120px; width: 240px; height: 240px; border-radius: 50%;
  background: rgba(255,255,255,.07);}
.hero h1 {margin: 0; font-size: 2.5rem; font-weight: 800; letter-spacing: -.02em; color: #fff;}
.hero p {margin: 10px 0 18px 0; font-size: 1.08rem; opacity: .92; max-width: 560px; color: #fff;}
.pill {display: inline-block; margin: 0 8px 8px 0; padding: 6px 14px; border-radius: 999px; font-size: .8rem; font-weight: 600;
  background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.25); color: #fff;}

.sec {font-weight: 700; font-size: 1.02rem; margin: 2px 0 12px 0; color: #c9d4ee;}
[data-testid="stForm"] {background: rgba(255,255,255,.04); border: 1px solid rgba(255,255,255,.09); border-radius: 22px;
  padding: 26px 28px 22px 28px; box-shadow: 0 10px 40px rgba(0,0,0,.25);}
[data-testid="stForm"] input, [data-testid="stForm"] [data-baseweb="select"] > div {border-radius: 12px !important;}
div[data-testid="stFormSubmitButton"] > button {
  width: 100%; border: 0; border-radius: 14px; padding: .85rem 1rem; font-weight: 700; font-size: 1.05rem; color: #fff;
  background: linear-gradient(90deg, #6366f1, #a855f7, #ec4899); box-shadow: 0 10px 30px rgba(124,92,255,.45);}
div[data-testid="stFormSubmitButton"] > button:hover {filter: brightness(1.1); transform: translateY(-1px);}
.stButton > button {border-radius: 999px; border: 1px solid rgba(255,255,255,.18); background: rgba(255,255,255,.06);
  color: #dbe4ff; font-weight: 600;}
.stButton > button:hover {border-color: #7c5cff; color: #fff;}

.result {margin-top: 0; padding: 30px 30px 26px 30px; border-radius: 24px; text-align: center;
  background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.10); box-shadow: 0 16px 50px rgba(0,0,0,.30);}
.result.low {box-shadow: 0 16px 60px rgba(34,197,94,.18); border-color: rgba(34,197,94,.45);}
.result.high {box-shadow: 0 16px 60px rgba(239,68,68,.20); border-color: rgba(239,68,68,.50);}
.verdict {font-size: 2rem; font-weight: 800; letter-spacing: -.01em; margin: 4px 0 2px 0;}
.verdict.low {color: #4ade80;}
.verdict.high {color: #f87171;}
.sub {color: #9fb0d0; font-size: .98rem; margin-bottom: 8px;}
.gauge {width: 100%; max-width: 420px; margin: 14px auto 0 auto; display: block;}
.tiles {display: flex; gap: 14px; margin-top: 18px; flex-wrap: wrap;}
.tile {flex: 1; min-width: 150px; padding: 14px 16px; border-radius: 16px; background: rgba(255,255,255,.06);
  border: 1px solid rgba(255,255,255,.08);}
.tile span {display: block; font-size: .78rem; color: #9fb0d0; font-weight: 600; text-transform: uppercase; letter-spacing: .05em;}
.tile b {display: block; margin-top: 4px; font-size: 1.5rem; color: #fff;}
.note {margin-top: 18px; font-size: .85rem; color: #8b9bbd;}
.footer {text-align: center; margin-top: 34px; font-size: .8rem; color: #6f7fa3;}
.status {font-size: .9rem; font-weight: 600;}
.brand {font-weight: 800; letter-spacing: -.01em; font-size: 1.1rem; color: #c9d4ee; padding-top: 8px;}
button[data-baseweb="tab"] {font-weight: 700; font-size: 1rem;}
</style>
"""

HERO = """
<div class="hero">
<h1>Credit Risk Predictor</h1>
<p>Enter the loan application details and get an instant estimate of the probability of default.</p>
<span class="pill">XGBoost model</span><span class="pill">FastAPI + Docker</span><span class="pill">MLflow registry</span>
</div>
"""


def build_payload(age, income, home, emp_length, intent, grade, amount, rate, default_on_file, hist_length):
    """Turn the form values into the JSON the API expects (11 raw columns)."""
    percent_income = min(amount / income, 1.0)  # the API accepts 0 to 1
    return {
        "person_age": int(age),
        "person_income": float(income),
        "person_home_ownership": home,
        "person_emp_length": float(emp_length),
        "loan_intent": intent,
        "loan_grade": grade,
        "loan_amnt": float(amount),
        "loan_int_rate": float(rate),
        "loan_percent_income": round(percent_income, 4),
        "cb_person_default_on_file": default_on_file,
        "cb_person_cred_hist_length": float(hist_length),
    }


def gauge_svg(prob, thr):
    """A half-circle meter: green to red, a dot at the probability and a tick at the decision threshold."""
    cx, cy, r = 100, 108, 80

    def point(p, radius):
        a = math.pi * (1 - p)
        return cx + radius * math.cos(a), cy - radius * math.sin(a)

    mx, my = point(prob, r)
    t1x, t1y = point(thr, r - 12)
    t2x, t2y = point(thr, r + 12)
    tlx, tly = point(thr, r + 22)
    tlx = min(max(tlx, 30), 170)
    color = "#ef4444" if prob >= thr else "#22c55e"
    return (
        '<svg viewBox="0 0 200 135" class="gauge" xmlns="http://www.w3.org/2000/svg">'
        '<defs><linearGradient id="riskGrad" x1="0" y1="0" x2="1" y2="0">'
        '<stop offset="0" stop-color="#22c55e"/><stop offset="0.5" stop-color="#facc15"/>'
        '<stop offset="1" stop-color="#ef4444"/></linearGradient></defs>'
        f'<path d="M {cx - r} {cy} A {r} {r} 0 0 1 {cx + r} {cy}" fill="none" stroke="rgba(255,255,255,.08)" '
        'stroke-width="16" stroke-linecap="round"/>'
        f'<path d="M {cx - r} {cy} A {r} {r} 0 0 1 {cx + r} {cy}" fill="none" stroke="url(#riskGrad)" '
        'stroke-width="16" stroke-linecap="round"/>'
        f'<line x1="{t1x:.1f}" y1="{t1y:.1f}" x2="{t2x:.1f}" y2="{t2y:.1f}" stroke="#ffffff" stroke-width="2.5"/>'
        f'<text x="{tlx:.1f}" y="{tly:.1f}" text-anchor="middle" font-size="8" fill="#c9d4ee">threshold {thr:.0%}</text>'
        f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="10" fill="#0b1220" stroke="{color}" stroke-width="4"/>'
        f'<text x="{cx}" y="{cy - 6}" text-anchor="middle" font-size="30" font-weight="800" fill="#ffffff">{prob:.0%}</text>'
        f'<text x="{cx}" y="{cy + 12}" text-anchor="middle" font-size="9" fill="#9fb0d0">probability of default</text>'
        f'<text x="{cx - r}" y="{cy + 24}" text-anchor="middle" font-size="8" fill="#6f7fa3">0%</text>'
        f'<text x="{cx + r}" y="{cy + 24}" text-anchor="middle" font-size="8" fill="#6f7fa3">100%</text>'
        '</svg>'
    )


def result_html(prob, thr, loan_pct, high):
    kind = "high" if high else "low"
    title = "High risk" if high else "Low risk"
    sub = (
        "The probability is at or above the decision threshold, so this application is flagged."
        if high else
        "The probability is below the decision threshold, so this application is not flagged."
    )
    return (
        f'<div class="result {kind}">'
        f'<div class="verdict {kind}">{title}</div>'
        f'<div class="sub">{sub}</div>'
        f'{gauge_svg(prob, thr)}'
        '<div class="tiles">'
        f'<div class="tile"><span>Default probability</span><b>{prob:.1%}</b></div>'
        f'<div class="tile"><span>Decision threshold</span><b>{thr:.0%}</b></div>'
        f'<div class="tile"><span>Loan / income</span><b>{loan_pct:.0%}</b></div>'
        '</div>'
        '<div class="note">Demo model for educational purposes. This is not a real lending decision.</div>'
        '</div>'
    )


def api_online(url):
    try:
        return requests.get(f"{url.rstrip('/')}/health", timeout=1.5).status_code == 200
    except requests.exceptions.RequestException:
        return False


def detect_api():
    for url in CANDIDATE_URLS:
        if api_online(url):
            return url
    return CANDIDATE_URLS[0]


# Light mode: the dark page is inverted by the browser; the colorful parts are inverted back so they keep their look.
LIGHT_CSS = """
<style>
html {filter: invert(1) hue-rotate(180deg);}
.hero, .kpi, div[data-testid="stFormSubmitButton"] > button,
.bfill, .vbar, .dot, .gauge path, .gauge circle, .donut circle, .lc path, .lc circle, .lc .lg {filter: invert(1) hue-rotate(180deg);}
</style>
"""


@st.cache_data(ttl=120, show_spinner=False)
def call_api(api_url, payload_json):
    """Ask the API for a prediction. Cached, so re-running the page with the same numbers does not call it again."""
    resp = requests.post(f"{api_url.rstrip('/')}/predict", data=payload_json,
                         headers={"Content-Type": "application/json"}, timeout=30)
    return resp.status_code, resp.text


def show_result():
    s = st.session_state
    if s["amount"] > s["income"]:
        st.warning("The loan is larger than the yearly income, so loan-to-income was capped at 100%.")

    payload = build_payload(s["age"], s["income"], s["home"], s["emp"], s["intent"], s["grade"],
                            s["amount"], s["rate"], s["default_on_file"], s["hist"])
    try:
        status, body = call_api(s["api_url"], json.dumps(payload))
    except requests.exceptions.RequestException:
        st.error(f"Could not reach the API at {s['api_url']}. Is the Docker container running?")
        return

    if status != 200:
        st.error(f"The API returned an error (HTTP {status}).")
        with st.expander("Details"):
            st.code(body)
        return

    data = json.loads(body)
    st.markdown(
        result_html(data["default_probability"], data["threshold"], payload["loan_percent_income"],
                    data["decision"] == 1),
        unsafe_allow_html=True,
    )


def predict_page():
    """The numbers on the left, the live result on the right. Change any number and the result updates."""
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        with st.container(border=True):
            st.markdown('<div class="sec">👤 About the applicant</div>', unsafe_allow_html=True)
            a, b = st.columns(2)
            with a:
                st.number_input("Age", min_value=18, max_value=100, key="age")
                st.number_input("Annual income ($)", min_value=1000, step=1000, key="income")
                st.selectbox("Home ownership", list(HOME), format_func=HOME.get, key="home")
            with b:
                st.number_input("Employment length (years)", min_value=0.0, max_value=60.0, step=0.5, key="emp")
                st.number_input("Credit history length (years)", min_value=0, max_value=60, key="hist")
                st.selectbox("Previous default on file?", ["N", "Y"],
                             format_func=lambda v: "Yes" if v == "Y" else "No", key="default_on_file")
            st.markdown('<div class="sec">💰 About the loan</div>', unsafe_allow_html=True)
            c, d = st.columns(2)
            with c:
                st.selectbox("Loan purpose", list(INTENT), format_func=INTENT.get, key="intent")
                st.number_input("Loan amount ($)", min_value=500, step=500, key="amount")
            with d:
                st.selectbox("Loan grade", list("ABCDEFG"), key="grade")
                st.number_input("Interest rate (%)", min_value=0.0, max_value=40.0, step=0.1, key="rate")
    with right:
        show_result()


def main():
    st.set_page_config(page_title="Credit Risk Predictor", page_icon="💳", layout="centered",
                       initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)
    if st.session_state.get("light", False):
        st.markdown(LIGHT_CSS, unsafe_allow_html=True)

    top_left, top_right = st.columns([4, 1.5])
    top_left.markdown('<div class="brand">💳 Credit Risk Lab</div>', unsafe_allow_html=True)
    top_right.toggle("☀️ Light mode", key="light")
    st.markdown(HERO, unsafe_allow_html=True)

    if "api_url" not in st.session_state:
        st.session_state["api_url"] = os.environ.get("API_URL") or detect_api()
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)

    with st.sidebar:
        st.header("Settings")
        api_url = st.text_input("API URL", key="api_url", help="Address of the running Prediction API")
        if api_online(api_url):
            st.markdown('<span class="status" style="color:#4ade80">● API online</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="status" style="color:#f87171">● API offline</span>', unsafe_allow_html=True)
        st.caption("Local Docker usually runs on port 8000 (or 9000).")

    tab_predict, tab_data, tab_model = st.tabs(["🔮 Predict", "📊 Data dashboard", "📈 Model performance"])
    with tab_predict:
        predict_page()
    with tab_data:
        render_dashboard()
    with tab_model:
        render_model_page()

    st.markdown(
        '<div class="footer">Gradient Boosting · scikit-learn · MLflow · FastAPI · Docker · GitHub Actions</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
