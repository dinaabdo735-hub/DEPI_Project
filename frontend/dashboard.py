"""Data dashboard: KPIs and charts about the loan data, drawn as plain HTML/SVG so they follow the page theme.

The helpers below do not call Streamlit (easy to test). Only render_dashboard() does.
"""
import io
import math
from pathlib import Path

import pandas as pd
import streamlit as st

CSV_NAME = "credit_risk_dataset.csv"
GRADE_ORDER = list("ABCDEFG")
INTENT_LABEL = {
    "EDUCATION": "Education", "MEDICAL": "Medical", "VENTURE": "Business venture",
    "PERSONAL": "Personal", "DEBTCONSOLIDATION": "Debt consolidation", "HOMEIMPROVEMENT": "Home improvement",
}
HOME_LABEL = {"RENT": "Rent", "OWN": "Own", "MORTGAGE": "Mortgage", "OTHER": "Other"}

DASH_CSS = """
<style>
.dgrid {display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 16px; align-items: stretch;}
@media (max-width: 760px) {.dgrid {grid-template-columns: 1fr;}}
.dgrid > .dcard {margin-bottom: 0;}
.dcard {display: flex; flex-direction: column; padding: 22px 24px; border-radius: 20px; margin-bottom: 16px;
  background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.09); box-shadow: 0 10px 36px rgba(0,0,0,.22);}
.dtitle {font-weight: 700; font-size: 1.02rem; color: #e8edf8; margin-bottom: 14px;}
.dhint {font-size: .8rem; color: #8b9bbd; margin-top: auto; padding-top: 10px;}
.kpis {display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 14px; margin: 6px 0 18px 0;}
.kpi {padding: 18px 20px; border-radius: 18px; color: #fff; box-shadow: 0 12px 34px rgba(0,0,0,.25);}
.kpi span {display: block; font-size: .76rem; font-weight: 600; text-transform: uppercase; letter-spacing: .06em; opacity: .85;}
.kpi b {display: block; margin-top: 6px; font-size: 1.9rem; font-weight: 800; letter-spacing: -.02em;}
.kpi i {display: block; margin-top: 2px; font-style: normal; font-size: .8rem; opacity: .8;}
.k1 {background: linear-gradient(135deg, #4f46e5, #7c3aed);}
.k2 {background: linear-gradient(135deg, #db2777, #f43f5e);}
.k3 {background: linear-gradient(135deg, #0891b2, #3b82f6);}
.k4 {background: linear-gradient(135deg, #059669, #14b8a6);}
.k5 {background: linear-gradient(135deg, #d97706, #f59e0b);}
.brow {display: flex; align-items: center; gap: 10px; margin-bottom: 11px;}
.blabel {width: 128px; font-size: .88rem; color: #c9d4ee; flex-shrink: 0;}
.btrack {flex: 1; height: 14px; border-radius: 999px; background: rgba(255,255,255,.08); overflow: hidden;}
.bfill {height: 100%; border-radius: 999px;}
.bval {width: 56px; text-align: right; font-weight: 700; font-size: .9rem; color: #fff;}
.bsub {width: 84px; text-align: right; font-size: .76rem; color: #8b9bbd;}
.vcols {display: flex; align-items: flex-end; gap: 10px; height: 210px; padding-top: 6px;}
.vcol {flex: 1; display: flex; flex-direction: column; justify-content: flex-end; align-items: center; height: 100%;}
.vtext {font-size: .74rem; font-weight: 700; color: #dbe4ff; margin-bottom: 4px;}
.vbar {width: 100%; max-width: 46px; border-radius: 9px 9px 3px 3px;}
.vlabel {margin-top: 7px; font-size: .78rem; color: #9fb0d0;}
.donutwrap {display: flex; align-items: center; justify-content: center; gap: 22px; flex-wrap: wrap; flex: 1;}
.donut {width: 170px; height: 170px;}
.legend div {margin: 7px 0; font-size: .9rem; color: #c9d4ee;}
.legend b {color: #fff;}
.dot {display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin-right: 8px;}
.insights {margin: 0; padding-left: 18px;}
.insights li {margin: 8px 0; color: #c9d4ee; font-size: .95rem; line-height: 1.5;}
.insights b {color: #fff;}
</style>
"""


# ---------- data ----------
def find_csv():
    here = Path(__file__).resolve().parent
    for folder in (here / "data", here.parent / "data", Path.cwd() / "data", Path.cwd(), here):
        candidate = folder / CSV_NAME
        if candidate.exists():
            return candidate
    return None


def clean(df):
    df = df.drop_duplicates().copy()
    df.loc[df["person_age"] > 100, "person_age"] = float("nan")
    df.loc[df["person_emp_length"] > df["person_age"], "person_emp_length"] = float("nan")
    return df


@st.cache_data
def load_path(path_str, mtime):
    return clean(pd.read_csv(path_str))


@st.cache_data
def load_bytes(raw):
    return clean(pd.read_csv(io.BytesIO(raw)))


def group_stats(df, col, order=None):
    g = df.groupby(col, observed=True)["loan_status"].agg(["count", "mean"]).rename(columns={"count": "n", "mean": "rate"})
    if order is not None:
        g = g.reindex([o for o in order if o in g.index])
    return g


def rate_color(rate):
    stops = [(0.0, (34, 197, 94)), (0.25, (250, 204, 21)), (0.5, (239, 68, 68))]
    rate = max(0.0, min(rate, 0.5))
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if rate <= b:
            t = (rate - a) / (b - a)
            return "#%02x%02x%02x" % tuple(round(ca[i] + (cb[i] - ca[i]) * t) for i in range(3))
    return "#ef4444"


# ---------- html builders ----------
def kpis_html(df):
    n = len(df)
    items = [
        ("k1", "Loan applications", f"{n:,}", "rows in the data"),
        ("k2", "Default rate", f"{df['loan_status'].mean():.1%}", f"{int(df['loan_status'].sum()):,} defaulted"),
        ("k3", "Average loan", f"${df['loan_amnt'].mean():,.0f}", "requested amount"),
        ("k4", "Average interest", f"{df['loan_int_rate'].mean():.1f}%", "per year"),
        ("k5", "Median income", f"${df['person_income'].median():,.0f}", "per year"),
    ]
    cells = "".join(f'<div class="kpi {c}"><span>{label}</span><b>{value}</b><i>{hint}</i></div>' for c, label, value, hint in items)
    return f'<div class="kpis">{cells}</div>'


def donut_html(df):
    rate = float(df["loan_status"].mean())
    n = len(df)
    c = 2 * math.pi * 42
    return (
        '<div class="dcard"><div class="dtitle">Loan outcome</div><div class="donutwrap">'
        '<svg viewBox="0 0 120 120" class="donut">'
        '<circle cx="60" cy="60" r="42" fill="none" stroke="#22c55e" stroke-width="16"/>'
        f'<circle cx="60" cy="60" r="42" fill="none" stroke="#ef4444" stroke-width="16" stroke-dasharray="{rate * c:.2f} {c:.2f}" transform="rotate(-90 60 60)"/>'
        f'<text x="60" y="62" text-anchor="middle" font-size="19" font-weight="800" fill="#ffffff">{rate:.0%}</text>'
        '<text x="60" y="77" text-anchor="middle" font-size="8" fill="#9fb0d0">defaulted</text></svg>'
        '<div class="legend">'
        f'<div><span class="dot" style="background:#22c55e"></span>Repaid: <b>{n - int(df["loan_status"].sum()):,}</b></div>'
        f'<div><span class="dot" style="background:#ef4444"></span>Defaulted: <b>{int(df["loan_status"].sum()):,}</b></div>'
        '</div></div></div>'
    )


def hbars_html(title, rows, hint=None):
    """rows: list of dicts with label, frac (0..1), text, sub, color."""
    body = "".join(
        f'<div class="brow"><span class="blabel">{r["label"]}</span>'
        f'<div class="btrack"><div class="bfill" style="width:{max(r["frac"], 0.02) * 100:.1f}%;background:{r["color"]}"></div></div>'
        f'<span class="bval">{r["text"]}</span><span class="bsub">{r.get("sub", "")}</span></div>'
        for r in rows
    )
    extra = f'<div class="dhint">{hint}</div>' if hint else ""
    return f'<div class="dcard"><div class="dtitle">{title}</div>{body}{extra}</div>'


def vcols_html(title, rows, hint=None, max_px=140):
    """rows: list of dicts with label, frac (0..1), text, color."""
    body = "".join(
        f'<div class="vcol"><span class="vtext">{r["text"]}</span>'
        f'<div class="vbar" style="height:{max(round(r["frac"] * max_px), 3)}px;background:{r["color"]}"></div>'
        f'<span class="vlabel">{r["label"]}</span></div>'
        for r in rows
    )
    extra = f'<div class="dhint">{hint}</div>' if hint else ""
    return f'<div class="dcard"><div class="dtitle">{title}</div><div class="vcols">{body}</div>{extra}</div>'


def pair_html(left, right):
    """Two cards side by side, always the same height."""
    return f'<div class="dgrid">{left}{right}</div>'


def purpose_card(df):
    g = group_stats(df, "loan_intent").sort_values("n", ascending=False)
    top = g["n"].max()
    rows = [dict(label=INTENT_LABEL.get(i, i), frac=r.n / top, text=f"{int(r.n):,}", sub=f"{r.rate:.0%} default",
                 color="linear-gradient(90deg,#6366f1,#a855f7)") for i, r in g.iterrows()]
    return hbars_html("Loans by purpose", rows, "Bar length is the number of loans; the grey text is the default rate.")


def grade_card(df):
    g = group_stats(df, "loan_grade", GRADE_ORDER)
    top = max(g["rate"].max(), 0.01)
    rows = [dict(label=i, frac=r.rate / top, text=f"{r.rate:.0%}", color=rate_color(r.rate)) for i, r in g.iterrows()]
    return vcols_html("Default rate by loan grade", rows, "Grade A is the safest, grade G the riskiest.")


def home_card(df):
    g = group_stats(df, "person_home_ownership").sort_values("rate", ascending=False)
    top = max(g["rate"].max(), 0.01)
    rows = [dict(label=HOME_LABEL.get(i, i), frac=r.rate / top, text=f"{r.rate:.0%}", sub=f"{int(r.n):,} loans",
                 color=rate_color(r.rate)) for i, r in g.iterrows()]
    return hbars_html("Default rate by home ownership", rows)


def age_card(df):
    ages = pd.cut(df["person_age"], [17, 25, 30, 40, 50, 100], labels=["18 to 25", "26 to 30", "31 to 40", "41 to 50", "51+"])
    g = df.assign(age_group=ages).groupby("age_group", observed=True)["loan_status"].agg(["count", "mean"])
    g.columns = ["n", "rate"]
    top = max(g["rate"].max(), 0.01)
    rows = [dict(label=str(i), frac=r.rate / top, text=f"{r.rate:.0%}", sub=f"{int(r.n):,} loans", color=rate_color(r.rate))
            for i, r in g.iterrows()]
    return hbars_html("Default rate by age group", rows)


def amount_card(df):
    bins = list(range(0, 40001, 5000))
    labels = [f"{a // 1000}-{b // 1000}k" for a, b in zip(bins[:-1], bins[1:])]
    counts = pd.cut(df["loan_amnt"], bins, labels=labels, include_lowest=True).value_counts(sort=False)
    top = max(int(counts.max()), 1)
    rows = [dict(label=str(i), frac=v / top, text=f"{int(v):,}", color="linear-gradient(180deg,#a855f7,#6366f1)")
            for i, v in counts.items()]
    return vcols_html("Loan amount distribution ($)", rows, "Number of loans in each amount range.")


def insights_html(df):
    out = []
    g = group_stats(df, "loan_grade", GRADE_ORDER)
    if len(g) >= 2:
        out.append(f"The default rate goes from <b>{g['rate'].iloc[0]:.0%}</b> for grade {g.index[0]} to <b>{g['rate'].iloc[-1]:.0%}</b> for grade {g.index[-1]}.")
    prior = group_stats(df, "cb_person_default_on_file")
    if {"Y", "N"} <= set(prior.index):
        out.append(f"Applicants with a previous default on file default <b>{prior.loc['Y', 'rate']:.0%}</b> of the time, versus <b>{prior.loc['N', 'rate']:.0%}</b> for the others.")
    p = group_stats(df, "loan_intent")
    if len(p):
        top = p["rate"].idxmax()
        out.append(f"Highest default rate by purpose: <b>{INTENT_LABEL.get(top, top)}</b> ({p['rate'].max():.0%}).")
    heavy = df["loan_percent_income"] >= 0.3
    if heavy.any() and (~heavy).any():
        out.append(f"Loans that are 30% or more of the yearly income default <b>{df.loc[heavy, 'loan_status'].mean():.0%}</b> of the time, versus <b>{df.loc[~heavy, 'loan_status'].mean():.0%}</b> for smaller loans.")
    items = "".join(f"<li>{t}</li>" for t in out)
    return f'<div class="dcard"><div class="dtitle">Key insights</div><ul class="insights">{items}</ul></div>'


# ---------- page ----------
def render_dashboard():
    st.markdown(DASH_CSS, unsafe_allow_html=True)

    path = find_csv()
    df = None
    if path is not None:
        df = load_path(str(path), path.stat().st_mtime)
    else:
        st.info(f"Put {CSV_NAME} in the 'data' folder (next to this app) or upload it here.")
        uploaded = st.file_uploader("Upload credit_risk_dataset.csv", type="csv")
        if uploaded is not None:
            df = load_bytes(uploaded.getvalue())
    if df is None:
        return

    f1, f2 = st.columns(2)
    intents = sorted(df["loan_intent"].dropna().unique())
    grades = [g for g in GRADE_ORDER if g in set(df["loan_grade"])]
    chosen_intents = f1.multiselect("Loan purpose", intents, default=intents, format_func=lambda v: INTENT_LABEL.get(v, v))
    chosen_grades = f2.multiselect("Loan grade", grades, default=grades)
    view = df[df["loan_intent"].isin(chosen_intents) & df["loan_grade"].isin(chosen_grades)]
    if view.empty:
        st.warning("No loans match the selected filters.")
        return

    st.markdown(kpis_html(view), unsafe_allow_html=True)
    st.markdown(pair_html(donut_html(view), purpose_card(view)), unsafe_allow_html=True)
    st.markdown(pair_html(grade_card(view), home_card(view)), unsafe_allow_html=True)
    st.markdown(pair_html(age_card(view), amount_card(view)), unsafe_allow_html=True)
    st.markdown(insights_html(view), unsafe_allow_html=True)
