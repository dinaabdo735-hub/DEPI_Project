"""'Model performance' page: how good the model is, drawn as plain HTML/SVG (follows the light/dark theme).

The numbers come from model_metrics.json. train_mlflow.py writes it after every training run; until then the file
holds the results printed in the team's final notebook. Helpers do not call Streamlit (easy to test).
"""
import json
from pathlib import Path

import streamlit as st

from dashboard import DASH_CSS, pair_html

METRICS_NAME = "model_metrics.json"
ENGINEERED = {"income_after_loan", "annual_interest", "interest_to_income", "age_at_first_credit"}
LABEL = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "precision": "Precision", "recall": "Recall", "f1": "F1"}

MODEL_CSS = """
<style>
.lead {padding: 22px 26px; border-radius: 20px; margin-bottom: 18px; font-size: 1.12rem; line-height: 1.6; color: #e8edf8;
  background: linear-gradient(135deg, rgba(99,102,241,.22), rgba(219,39,119,.16)); border: 1px solid rgba(255,255,255,.12);}
.lead b {color: #fff;}
.mtable {width: 100%; border-collapse: collapse; font-size: .9rem;}
.mtable th {text-align: right; font-size: .68rem; text-transform: uppercase; letter-spacing: .04em; color: #8b9bbd; padding: 6px 5px; white-space: nowrap;}
.mtable td {text-align: right; padding: 10px 5px; color: #c9d4ee; border-top: 1px solid rgba(255,255,255,.07);}
.mtable th:first-child, .mtable td:first-child {text-align: left; white-space: nowrap;}
.mtable td.best {color: #fff; font-weight: 800;}
.mtable tr.chosen td {background: rgba(124,92,255,.14);}
.badge {display: inline-block; margin-left: 8px; padding: 2px 9px; border-radius: 999px; font-size: .68rem; font-weight: 700;
  background: #7c5cff; color: #fff;}
.cm {display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 4px;}
.cmc {padding: 16px 12px; border-radius: 14px; text-align: center; border: 1px solid rgba(255,255,255,.08);}
.cmc b {display: block; font-size: 1.6rem; color: #fff;}
.cmc span {font-size: .78rem; color: #c9d4ee;}
.cmc.good {background: rgba(34,197,94,.18);}
.cmc.bad {background: rgba(239,68,68,.18);}
.chips {display: flex; flex-wrap: wrap; gap: 8px; margin: 6px 0 12px 0;}
.chip {padding: 5px 12px; border-radius: 999px; font-size: .8rem; font-weight: 600; color: #dbe4ff;
  background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.12);}
.chip.eng {background: rgba(124,92,255,.22); border-color: rgba(124,92,255,.55);}
.plain {margin: 0; padding-left: 18px;}
.plain li {margin: 7px 0; color: #c9d4ee; font-size: .93rem; line-height: 1.5;}
.plain b {color: #fff;}
.lc {width: 100%; height: auto; display: block;}
</style>
"""


# ---------- data ----------
def find_metrics():
    here = Path(__file__).resolve().parent
    for folder in (here / "data", here.parent / "data", Path.cwd() / "data", Path.cwd(), here):
        candidate = folder / METRICS_NAME
        if candidate.exists():
            return candidate
    return None


@st.cache_data
def load_metrics(path_str, mtime):
    with open(path_str, encoding="utf-8") as f:
        return json.load(f)


# ---------- html builders ----------
def headline_html(m):
    t = m["test"]
    return (
        '<div class="lead">'
        f'The <b>{m["model"]}</b> model catches about <b>{t["recall"] * 100:.0f} out of every 100</b> customers who will default. '
        f'When it flags someone as high risk, it is right about <b>{t["precision"] * 100:.0f} times out of 100</b>. '
        f'A customer is flagged when the probability is <b>{m["threshold"]:.0%}</b> or more.'
        '</div>'
    )


def metric_kpis_html(m):
    t = m["test"]
    items = [
        ("k1", "Precision", f'{t["precision"]:.1%}', "flagged and really defaulted"),
        ("k2", "Recall", f'{t["recall"]:.1%}', "defaulters caught"),
        ("k3", "F1 score", f'{t["f1"]:.1%}', "balance of the two"),
        ("k4", "Accuracy", f'{t["accuracy"]:.1%}', "all correct decisions"),
        ("k5", "ROC-AUC", f'{t["roc_auc"]:.3f}', "ranking quality"),
    ]
    cells = "".join(f'<div class="kpi {c}"><span>{a}</span><b>{b}</b><i>{h}</i></div>' for c, a, b, h in items)
    return f'<div class="kpis">{cells}</div>'


def compare_html(m):
    cols = ["pr_auc", "roc_auc", "precision", "recall", "f1"]
    best = {c: max(v[c] for v in m["cv"].values()) for c in cols}
    head = "".join(f"<th>{LABEL[c]}</th>" for c in cols)
    body = ""
    for name, v in m["cv"].items():
        chosen = name == m["model"]
        cells = "".join(f'<td class="{"best" if abs(v[c] - best[c]) < 1e-12 else ""}">{v[c]:.3f}</td>' for c in cols)
        badge = '<span class="badge">selected</span>' if chosen else ""
        body += f'<tr class="{"chosen" if chosen else ""}"><td>{name}{badge}</td>{cells}</tr>'
    return (
        '<div class="dcard"><div class="dtitle">Model comparison (5-fold cross-validation)</div>'
        f'<table class="mtable"><tr><th>Model</th>{head}</tr>{body}</table>'
        '<ul class="plain" style="margin-top:14px">'
        '<li><b>Precision</b>: of the customers flagged as high risk, how many really default.</li>'
        '<li><b>Recall</b>: of the customers who really default, how many are caught.</li>'
        '<li><b>PR-AUC</b>: how well defaulters are separated from safe customers across all thresholds (1.0 is perfect).</li></ul>'
        '<div class="dhint">Bold = best in each column. The model was chosen by the highest PR-AUC '
        '(the data is imbalanced, so PR-AUC is more informative than accuracy).</div></div>'
    )


def confusion_html(c):
    return (
        '<div class="dcard"><div class="dtitle">Confusion matrix (test set)</div><div class="cm">'
        f'<div class="cmc good"><b>{c["tn"]:,}</b><span>Correctly cleared</span></div>'
        f'<div class="cmc bad"><b>{c["fp"]:,}</b><span>Wrongly flagged</span></div>'
        f'<div class="cmc bad"><b>{c["fn"]:,}</b><span>Missed defaulters</span></div>'
        f'<div class="cmc good"><b>{c["tp"]:,}</b><span>Correctly flagged</span></div>'
        '</div><div class="dhint">Rows: actual outcome. The test set was used only once, for this final check.</div></div>'
    )


def line_chart_svg(xs, series, x_label, y_label, y_min, y_max, vline=None, vline_label="", mark_best=False, x_ticks=None):
    """A small line chart. series: list of dicts with name, color, values."""
    w, h, left, right, top, bottom = 560, 300, 58, 18, 22, 52
    pw, ph = w - left - right, h - top - bottom
    xmin, xmax = min(xs), max(xs)

    def px(x):
        return left + (x - xmin) / (xmax - xmin) * pw

    def py(y):
        return top + (1 - (y - y_min) / (y_max - y_min)) * ph

    out = [f'<svg viewBox="0 0 {w} {h}" class="lc" xmlns="http://www.w3.org/2000/svg">']
    for i in range(6):
        yv = y_min + (y_max - y_min) * i / 5
        out.append(f'<line x1="{left}" y1="{py(yv):.1f}" x2="{w - right}" y2="{py(yv):.1f}" stroke="rgba(255,255,255,.09)"/>')
        out.append(f'<text x="{left - 8}" y="{py(yv) + 3:.1f}" text-anchor="end" font-size="13" fill="#9fb0d0">{yv:.2f}</text>')
    for xv in (x_ticks or xs):
        out.append(f'<text x="{px(xv):.1f}" y="{h - bottom + 16}" text-anchor="middle" font-size="13" fill="#9fb0d0">{xv:g}</text>')
    out.append(f'<text x="{left + pw / 2:.1f}" y="{h - 8}" text-anchor="middle" font-size="14" fill="#c9d4ee">{x_label}</text>')
    out.append(f'<text x="16" y="{top + ph / 2:.1f}" text-anchor="middle" font-size="14" fill="#c9d4ee" transform="rotate(-90 14 {top + ph / 2:.1f})">{y_label}</text>')
    if vline is not None:
        out.append(f'<line x1="{px(vline):.1f}" y1="{top}" x2="{px(vline):.1f}" y2="{top + ph}" stroke="#ffffff" stroke-width="1.5" stroke-dasharray="5 4"/>')
        out.append(f'<text x="{px(vline) + 6:.1f}" y="{top + 12}" font-size="13" fill="#ffffff">{vline_label}</text>')
    for s in series:
        pts = " ".join(f"{px(x):.1f},{py(v):.1f}" for x, v in zip(xs, s["values"]))
        out.append(f'<path d="M {pts.replace(" ", " L ")}" fill="none" stroke="{s["color"]}" stroke-width="2.5" stroke-linejoin="round"/>')
        if mark_best:
            k = max(range(len(xs)), key=lambda i: s["values"][i])
            out.append(f'<circle cx="{px(xs[k]):.1f}" cy="{py(s["values"][k]):.1f}" r="6" fill="{s["color"]}"/>')
    for i, s in enumerate(series):
        y0 = top + ph - 12 - (len(series) - 1 - i) * 22
        out.append(f'<line class="lg" x1="{w - right - 150}" y1="{y0}" x2="{w - right - 124}" y2="{y0}" stroke="{s["color"]}" stroke-width="3.5"/>')
        out.append(f'<text x="{w - right - 116}" y="{y0 + 5}" font-size="14" fill="#c9d4ee">{s["name"]}</text>')
    out.append("</svg>")
    return "".join(out)


def rfe_card(m):
    r = m["rfe"]
    chart = line_chart_svg(r["n_features"], [
        {"name": "Random Forest", "color": "#a855f7", "values": r["Random Forest"]},
        {"name": "XGBoost", "color": "#38bdf8", "values": r["XGBoost"]},
    ], "Number of features kept by RFE", "CV PR-AUC", 0.2, 0.95, mark_best=True)
    best_n = r["n_features"][max(range(len(r["XGBoost"])), key=lambda i: r["XGBoost"][i])]
    return (f'<div class="dcard"><div class="dtitle">Feature selection (RFE)</div>{chart}'
            f'<div class="dhint">Features are removed one by one. The score stops improving after about {best_n} features, '
            'so the extra ones add little.</div></div>')


def threshold_card(m):
    tc = m["threshold_curve"]
    chart = line_chart_svg(tc["threshold"], [
        {"name": "Precision", "color": "#38bdf8", "values": tc["precision"]},
        {"name": "Recall", "color": "#f472b6", "values": tc["recall"]},
    ], "Decision threshold", "Score", 0.0, 1.0, vline=m["threshold"], vline_label=f'chosen: {m["threshold"]:.2f}',
        x_ticks=[0.1, 0.3, 0.5, 0.7, 0.9])
    return (f'<div class="dcard"><div class="dtitle">Why the threshold is {m["threshold"]:.2f}</div>{chart}'
            '<div class="dhint">Highest recall while precision stays at 0.80 or more (measured on training data, not on the test set).</div></div>')


def details_html(m):
    chips = "".join(f'<span class="chip{" eng" if f in ENGINEERED else ""}">{f}</span>' for f in m["features"])
    return (
        '<div class="dcard"><div class="dtitle">How the model was built</div>'
        f'<div class="dhint" style="margin-top:0">Features used by {m["model"]} ({len(m["features"])}). Purple = engineered from the raw columns.</div>'
        f'<div class="chips">{chips}</div>'
        '<ul class="plain">'
        '<li>Data split 80% training and 20% test, 5-fold cross-validation on the training part.</li>'
        '<li>Hyperparameters tuned with RandomizedSearchCV; features chosen with recursive feature elimination.</li>'
        '<li>Missing values are filled with the median and impossible values (age over 100) are removed inside the model.</li>'
        '<li>The data has no bank balance, only income, so ability to pay is estimated from income and loan terms.</li>'
        f'<li>Numbers come from: <b>{m["source"]}</b>.</li></ul></div>'
    )


# ---------- page ----------
def render_model_page():
    st.markdown(DASH_CSS + MODEL_CSS, unsafe_allow_html=True)
    path = find_metrics()
    if path is None:
        st.info(f"{METRICS_NAME} was not found. Put it in the 'data' folder next to this app.")
        return
    m = load_metrics(str(path), path.stat().st_mtime)

    st.markdown(headline_html(m), unsafe_allow_html=True)
    st.markdown(metric_kpis_html(m), unsafe_allow_html=True)
    left = compare_html(m)
    right = confusion_html(m["confusion"]) if m.get("confusion") else details_html(m)
    st.markdown(pair_html(left, right), unsafe_allow_html=True)
    if m.get("rfe") and m.get("threshold_curve"):
        st.markdown(pair_html(rfe_card(m), threshold_card(m)), unsafe_allow_html=True)
    elif m.get("rfe"):
        st.markdown(rfe_card(m), unsafe_allow_html=True)
    if m.get("confusion"):
        st.markdown(details_html(m), unsafe_allow_html=True)
