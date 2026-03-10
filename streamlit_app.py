"""
streamlit_app.py
AAPL Forecast Guardrail Engine — Interactive Dashboard
Run: streamlit run streamlit_app.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import linprog
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AAPL Guardrail Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    background-color: #0A0E1A;
    color: #C9D1D9;
}
.main { background-color: #0A0E1A; }
.block-container { padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1300px; }

[data-testid="stSidebar"] {
    background: #0D1117;
    border-right: 1px solid #1C2333;
}

.metric-card {
    background: linear-gradient(135deg, #0D1117 0%, #161B27 100%);
    border: 1px solid #1C2333;
    border-radius: 8px;
    padding: 16px 20px;
    margin-bottom: 10px;
}
.metric-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    color: #484F58;
    text-transform: uppercase;
    letter-spacing: 1.8px;
    margin-bottom: 5px;
}
.metric-value {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.6rem;
    font-weight: 600;
    color: #58A6FF;
    line-height: 1.1;
}
.metric-delta {
    font-size: 0.75rem;
    color: #8B949E;
    margin-top: 3px;
}
.metric-good  { color: #3FB950; }
.metric-warn  { color: #D29922; }
.metric-bad   { color: #F85149; }

.section-divider {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem;
    color: #484F58;
    text-transform: uppercase;
    letter-spacing: 2.5px;
    border-bottom: 1px solid #1C2333;
    padding-bottom: 5px;
    margin: 22px 0 14px 0;
}
.constraint-box {
    background: #0D1117;
    border: 1px solid #1C2333;
    border-left: 3px solid #58A6FF;
    padding: 10px 14px;
    border-radius: 0 6px 6px 0;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.80rem;
    margin: 5px 0;
}
h1, h2, h3 { color: #E6EDF3 !important; font-family: 'IBM Plex Sans', sans-serif !important; }
</style>
""", unsafe_allow_html=True)

# ── Plotly theme ───────────────────────────────────────────────────────────────
PL = dict(
    paper_bgcolor="#0A0E1A", plot_bgcolor="#0D1117",
    font=dict(family="IBM Plex Sans", color="#C9D1D9", size=12),
    xaxis=dict(gridcolor="#1C2333", zeroline=False, showline=True, linecolor="#1C2333"),
    yaxis=dict(gridcolor="#1C2333", zeroline=False, showline=True, linecolor="#1C2333"),
    legend=dict(bgcolor="#0D1117", bordercolor="#1C2333", borderwidth=1),
    margin=dict(t=45, b=35, l=55, r=20),
)
C = dict(actual="#58A6FF", lstm="#F0883E", lp="#3FB950", cp="#BC8CFF", band="#3FB950")

# ── Data loading ───────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    aapl = pd.read_csv("data/AAPL_stock.csv", parse_dates=["Date"], index_col="Date")
    base = pd.read_csv("data/AAPL_guardrail_forecast.csv", parse_dates=["Date"], index_col="Date")
    return aapl, base

@st.cache_data
def run_optimisation(adj_pct, band_pct, daily_cap, budget_mult, smooth_thresh):
    _, base = load_data()
    fc  = base["LSTM_Forecast"].values.astype(float)
    act = base["Actual"].values.astype(float)
    n   = len(fc)
    budget = budget_mult * 0.015 * fc.mean() * n

    # LP
    total_vars = 2*n + (n-1)
    c_obj = np.zeros(total_vars); c_obj[n:2*n] = 1.0
    rows_A, rows_b = [], []
    for t in range(n):
        r=np.zeros(total_vars); r[t]=1.0; r[n+t]=-1.0; rows_A.append(r.copy()); rows_b.append(fc[t])
        r[t]=-1.0; r[n+t]=-1.0; rows_A.append(r.copy()); rows_b.append(-fc[t])
    for t in range(1, n):
        r=np.zeros(total_vars); r[t]=1.0; r[t-1]=-1.0; rows_A.append(r.copy()); rows_b.append(daily_cap*fc[t-1])
        r[t]=-1.0; r[t-1]=1.0; rows_A.append(r.copy()); rows_b.append(daily_cap*fc[t-1])
    r=np.zeros(total_vars); r[n:2*n]=1.0; rows_A.append(r); rows_b.append(budget)
    limit=max(adj_pct, band_pct)
    bounds=list(zip((1-limit)*fc,(1+limit)*fc))+[(0,None)]*n+[(0,None)]*(n-1)
    res = linprog(c_obj, A_ub=np.array(rows_A), b_ub=np.array(rows_b), bounds=bounds, method="highs")
    lp = res.x[:n] if res.status==0 else np.clip(fc,(1-limit)*fc,(1+limit)*fc)

    # CP
    adj = lp.copy(); lb=(1-band_pct)*fc; ub=(1+band_pct)*fc
    for _ in range(300):
        prev=adj.copy()
        for t in range(1,n):
            cap=daily_cap*adj[t-1]; adj[t]=np.clip(adj[t],adj[t-1]-cap,adj[t-1]+cap)
        for t in range(n-2,-1,-1):
            cap=daily_cap*adj[t+1]; adj[t]=np.clip(adj[t],adj[t+1]-cap,adj[t+1]+cap)
        for t in range(1,n-1):
            sd=adj[t+1]-2*adj[t]+adj[t-1]
            if abs(sd)>smooth_thresh:
                alpha=min(0.5,(abs(sd)-smooth_thresh)/abs(sd)); adj[t]+=alpha*(0.5*(adj[t-1]+adj[t+1])-adj[t])
        adj=np.clip(adj,lb,ub)
        if np.max(np.abs(adj-prev))<1e-6: break
    cp = adj

    return fc, act, lp, cp, base.index

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 Guardrail Engine")
    st.markdown("*AAPL · LSTM + LP + CP*")
    st.markdown("---")

    page = st.radio("", [
        "① Forecast Overview",
        "② Guardrail Controls",
        "③ Optimisation Results",
        "④ Constraint Diagnostics",
        "⑤ Model Comparison",
    ], label_visibility="collapsed")

    st.markdown("---")
    st.markdown('<div class="section-divider">Parameters</div>', unsafe_allow_html=True)
    adj_pct      = st.slider("Adjustment Limit %",  1, 10,  5) / 100
    band_pct     = st.slider("Confidence Band %",   5, 20, 10) / 100
    daily_cap    = st.slider("Daily Cap %",          1,  8,  3) / 100
    budget_mult  = st.slider("Budget Multiplier",  0.5, 4.0, 1.0, step=0.5)
    smooth_thresh= st.slider("Smooth Threshold",   0.2, 1.5, 0.4, step=0.1)

    st.markdown("---")
    st.markdown('<div class="section-divider">Pipeline</div>', unsafe_allow_html=True)
    for step in ["AAPL_stock.csv", "LSTM Raw Forecast", "LP Layer (C1–C4)", "CP Layer (C4–C5)", "Final Forecast"]:
        st.markdown(f'<div class="constraint-box">{step}</div>', unsafe_allow_html=True)

# ── Run ────────────────────────────────────────────────────────────────────────
aapl, base = load_data()
fc, act, lp, cp, dates = run_optimisation(adj_pct, band_pct, daily_cap, budget_mult, smooth_thresh)

def violations(arr, fc, cap, thresh):
    c4 = int(np.sum(np.abs(np.diff(arr))/arr[:-1] > cap+1e-6))
    c5 = int(np.sum(np.abs(np.diff(arr,n=2)) > thresh+1e-6))
    return c4, c5

c4_raw, c5_raw = violations(fc,  fc, daily_cap, smooth_thresh)
c4_lp,  c5_lp  = violations(lp,  fc, daily_cap, smooth_thresh)
c4_cp,  c5_cp  = violations(cp,  fc, daily_cap, smooth_thresh)

def kpi(label, value, sub="", colour="#58A6FF"):
    return f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value" style="color:{colour}">{value}</div><div class="metric-delta">{sub}</div></div>'

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1
# ══════════════════════════════════════════════════════════════════════════════
if page == "① Forecast Overview":
    st.title("Forecast Overview")
    st.markdown("*AAPL Adj Close · LSTM trained 2005–2016 · Test window 2017–2018 (442 trading days)*")

    c1, c2, c3, c4 = st.columns(4)
    mae = float(np.mean(np.abs(act-fc))); rmse = float(np.sqrt(np.mean((act-fc)**2)))
    with c1: st.markdown(kpi("Forecast Rows", f"{len(fc):,}", "Mar 2017 → Dec 2018"), unsafe_allow_html=True)
    with c2: st.markdown(kpi("LSTM MAE", f"${mae:.2f}", "Mean absolute error"), unsafe_allow_html=True)
    with c3: st.markdown(kpi("LSTM RMSE", f"${rmse:.2f}", "Root mean squared error"), unsafe_allow_html=True)
    with c4: st.markdown(kpi("Mean Forecast", f"${fc.mean():.2f}", "Avg predicted price"), unsafe_allow_html=True)

    st.markdown('<div class="section-divider">Full Price History (1980–2022)</div>', unsafe_allow_html=True)
    adj_col = "Adj Close" if "Adj Close" in aapl.columns else "Adj_Close"
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=aapl.index, y=aapl[adj_col], name="Full History",
                             line=dict(color=C["actual"], width=0.8)))
    fig.add_vrect(x0=str(dates.min().date()), x1=str(dates.max().date()),
                  fillcolor=C["cp"], opacity=0.10,
                  annotation_text="Forecast Window", annotation_position="top left")
    fig.update_layout(**PL, title="AAPL Adj Close — Full History with Forecast Window", height=330)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-divider">LSTM Forecast vs Actual (2017–2018)</div>', unsafe_allow_html=True)
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=dates, y=act, name="Actual",        line=dict(color=C["actual"], width=2)))
    fig2.add_trace(go.Scatter(x=dates, y=fc,  name="LSTM Forecast", line=dict(color=C["lstm"], width=1.6, dash="dash")))
    fig2.update_layout(**PL, title="Actual vs LSTM Raw Forecast", height=370)
    st.plotly_chart(fig2, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2
# ══════════════════════════════════════════════════════════════════════════════
elif page == "② Guardrail Controls":
    st.title("Guardrail Controls")
    st.markdown("*Adjust parameters in the sidebar — all charts update live*")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(kpi("C1 — Adj Limit",    f"±{adj_pct*100:.0f}%",  "|adj − fc| ≤ adj_pct × fc"), unsafe_allow_html=True)
        st.markdown(kpi("C3 — Budget",       f"${budget_mult*0.015*fc.mean()*len(fc):,.0f}", f"Multiplier: {budget_mult}×"), unsafe_allow_html=True)
        st.markdown(kpi("C5 — Smoothness",   f"{smooth_thresh:.1f}",   "Max 2nd-order difference"), unsafe_allow_html=True)
    with c2:
        st.markdown(kpi("C2 — Conf Band",    f"±{band_pct*100:.0f}%",  f"[{1-band_pct:.0%}×fc, {1+band_pct:.0%}×fc]"), unsafe_allow_html=True)
        st.markdown(kpi("C4 — Daily Cap",    f"±{daily_cap*100:.0f}%", "|adj_t − adj_(t-1)| / adj_(t-1)"), unsafe_allow_html=True)

    st.markdown('<div class="section-divider">LSTM Forecast + Active Confidence Band</div>', unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(dates)+list(dates[::-1]),
        y=list((1+band_pct)*fc)+list((1-band_pct)*fc[::-1]),
        fill="toself", fillcolor=f"rgba(63,185,80,0.08)",
        line=dict(color="rgba(0,0,0,0)"), name=f"±{band_pct*100:.0f}% Band"))
    fig.add_trace(go.Scatter(x=dates, y=act, name="Actual",   line=dict(color=C["actual"], width=1.8)))
    fig.add_trace(go.Scatter(x=dates, y=fc,  name="LSTM",     line=dict(color=C["lstm"],   width=1.5, dash="dash")))
    fig.update_layout(**PL, title="LSTM Forecast with Confidence Band", height=390)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-divider">Constraint Reference</div>', unsafe_allow_html=True)
    cdf = pd.DataFrame({
        "Constraint": ["C1","C2","C3","C4","C5"],
        "Layer": ["LP","LP","LP","LP + CP","CP"],
        "Active Value": [f"±{adj_pct*100:.0f}%", f"±{band_pct*100:.0f}%",
                         f"${budget_mult*0.015*fc.mean()*len(fc):,.0f}",
                         f"±{daily_cap*100:.0f}%", f"{smooth_thresh:.1f}"],
        "What it prevents": [
            "Model output jumping too far from LSTM",
            "Adjusted price leaving realistic bounds",
            "Over-correcting cumulative adjustments",
            "Day-to-day price spikes",
            "Sharp curvature / zig-zag patterns",
        ]
    })
    st.dataframe(cdf, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3
# ══════════════════════════════════════════════════════════════════════════════
elif page == "③ Optimisation Results":
    st.title("Optimisation Results")
    st.markdown("*Three layers visualised together — see where each stage makes its adjustments*")

    c1, c2, c3, c4 = st.columns(4)
    with c1: st.markdown(kpi("LP Rows Adjusted", f"{int(np.sum(np.abs(lp-fc)>0.001)):,}", f"${np.sum(np.abs(lp-fc)):.2f} total"), unsafe_allow_html=True)
    with c2: st.markdown(kpi("CP Rows Adjusted", f"{int(np.sum(np.abs(cp-fc)>0.001)):,}", f"${np.sum(np.abs(cp-fc)):.2f} total"), unsafe_allow_html=True)
    with c3: st.markdown(kpi("LP MAE", f"${np.mean(np.abs(act-lp)):.4f}", f"LSTM: ${np.mean(np.abs(act-fc)):.4f}"), unsafe_allow_html=True)
    with c4: st.markdown(kpi("CP MAE", f"${np.mean(np.abs(act-cp)):.4f}", f"LSTM: ${np.mean(np.abs(act-fc)):.4f}"), unsafe_allow_html=True)

    st.markdown('<div class="section-divider">Three-Layer Forecast</div>', unsafe_allow_html=True)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.06)
    fig.add_trace(go.Scatter(x=dates, y=act, name="Actual",      line=dict(color=C["actual"], width=2)),   row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=fc,  name="① LSTM Raw",  line=dict(color=C["lstm"],   width=1.4, dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=lp,  name="② LP Adj",    line=dict(color=C["lp"],     width=1.4, dash="dot")),  row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=cp,  name="③ CP Final",  line=dict(color=C["cp"],     width=2)),   row=1, col=1)
    fig.add_trace(go.Scatter(
        x=list(dates)+list(dates[::-1]),
        y=list((1+band_pct)*fc)+list((1-band_pct)*fc[::-1]),
        fill="toself", fillcolor="rgba(63,185,80,0.06)",
        line=dict(color="rgba(0,0,0,0)"), name="LP Band", showlegend=True), row=1, col=1)
    delta = cp - fc
    fig.add_trace(go.Bar(x=dates, y=delta,
                         marker_color=[C["lp"] if v>=0 else C["cp"] for v in delta],
                         name="CP Δ", opacity=0.75), row=2, col=1)
    fig.update_layout(**PL, title="Forecast Guardrail Engine — All Layers", height=520)
    fig.update_yaxes(title_text="Price (USD)", row=1, col=1)
    fig.update_yaxes(title_text="Δ (USD)",     row=2, col=1)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-divider">Last 15 Trading Days</div>', unsafe_allow_html=True)
    tail = pd.DataFrame({
        "Date": dates[-15:].strftime("%Y-%m-%d"),
        "Actual": act[-15:].round(3),
        "LSTM": fc[-15:].round(3),
        "LP": lp[-15:].round(3),
        "CP": cp[-15:].round(3),
        "LP Δ": (lp[-15:]-fc[-15:]).round(3),
        "CP Δ": (cp[-15:]-fc[-15:]).round(3),
    })
    st.dataframe(tail, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4
# ══════════════════════════════════════════════════════════════════════════════
elif page == "④ Constraint Diagnostics":
    st.title("Constraint Diagnostics")
    st.markdown("*Which constraints were binding, and by how much did guardrails reduce violations?*")

    layers = ["Raw LSTM", "LP Adjusted", "CP Final"]
    arrs   = [fc, lp, cp]
    rows   = []
    for lbl, arr in zip(layers, arrs):
        c4v, c5v = violations(arr, fc, daily_cap, smooth_thresh)
        rows.append({
            "Layer": lbl,
            "C4 Violations": c4v, "C5 Violations": c5v,
            "MAE vs Actual": round(float(np.mean(np.abs(act-arr))),4),
            "Volatility σ(Δ)": round(float(np.std(np.diff(arr))),4),
        })
    viol_df = pd.DataFrame(rows)
    st.dataframe(viol_df, use_container_width=True, hide_index=True)

    st.markdown('<div class="section-divider">Violation Heatmap</div>', unsafe_allow_html=True)
    z = [[rows[i]["C4 Violations"], rows[i]["C5 Violations"]] for i in range(3)]
    fig_h = go.Figure(data=go.Heatmap(
        z=z, x=["C4 Daily Cap", "C5 Smoothness"], y=layers,
        colorscale="RdYlGn_r",
        text=[[str(v) for v in row] for row in z],
        texttemplate="%{text}", textfont={"size":16},
    ))
    fig_h.update_layout(**PL, title="Violations: C4 Daily Cap & C5 Smoothness", height=250)
    st.plotly_chart(fig_h, use_container_width=True)

    st.markdown('<div class="section-divider">30-Day Rolling MAE — All Layers</div>', unsafe_allow_html=True)
    fig_r = go.Figure()
    for lbl, arr, color in [("LSTM",fc,C["lstm"]),("LP",lp,C["lp"]),("CP",cp,C["cp"])]:
        s = pd.Series(np.abs(act-arr), index=dates)
        fig_r.add_trace(go.Scatter(x=dates, y=s.rolling(30).mean(),
                                   name=f"{lbl} 30d-MAE", line=dict(color=color, width=2)))
    fig_r.update_layout(**PL, title="30-Day Rolling MAE — LSTM vs LP vs CP", height=350)
    st.plotly_chart(fig_r, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⑤ Model Comparison":
    st.title("Model Comparison")
    st.markdown("*Side-by-side accuracy, volatility, and adjustment size*")

    comp = pd.DataFrame([
        {"Model":"① Raw LSTM",    "MAE":round(float(np.mean(np.abs(act-fc))),4),
         "RMSE":round(float(np.sqrt(np.mean((act-fc)**2))),4),
         "Volatility σ(Δ)":round(float(np.std(np.diff(fc))),4),
         "Total Adj":0, "C4 Viol":c4_raw, "C5 Viol":c5_raw},
        {"Model":"② LP Adjusted", "MAE":round(float(np.mean(np.abs(act-lp))),4),
         "RMSE":round(float(np.sqrt(np.mean((act-lp)**2))),4),
         "Volatility σ(Δ)":round(float(np.std(np.diff(lp))),4),
         "Total Adj":round(float(np.sum(np.abs(lp-fc))),4),
         "C4 Viol":c4_lp, "C5 Viol":c5_lp},
        {"Model":"③ CP Final",    "MAE":round(float(np.mean(np.abs(act-cp))),4),
         "RMSE":round(float(np.sqrt(np.mean((act-cp)**2))),4),
         "Volatility σ(Δ)":round(float(np.std(np.diff(cp))),4),
         "Total Adj":round(float(np.sum(np.abs(cp-fc))),4),
         "C4 Viol":c4_cp, "C5 Viol":c5_cp},
    ])
    st.dataframe(comp.set_index("Model"), use_container_width=True)

    st.markdown('<div class="section-divider">Metric Charts</div>', unsafe_allow_html=True)
    fig_b = make_subplots(rows=1, cols=3,
                          subplot_titles=["MAE vs Actual","Forecast Volatility","Total Adjustment"])
    mnames = ["LSTM","LP","CP"]; mcolors = [C["lstm"],C["lp"],C["cp"]]
    for ci, metric in enumerate(["MAE","Volatility σ(Δ)","Total Adj"], start=1):
        vals = list(comp[metric])
        fig_b.add_trace(go.Bar(x=mnames, y=vals, marker_color=mcolors,
                               text=[f"{v:.3f}" for v in vals], textposition="outside",
                               showlegend=False), row=1, col=ci)
    fig_b.update_layout(**PL, height=360, title="Performance Comparison")
    st.plotly_chart(fig_b, use_container_width=True)

    st.markdown('<div class="section-divider">Error Distributions</div>', unsafe_allow_html=True)
    fig_e = go.Figure()
    for lbl, arr, color in [("LSTM",fc,C["lstm"]),("LP",lp,C["lp"]),("CP",cp,C["cp"])]:
        fig_e.add_trace(go.Histogram(x=act-arr, name=lbl, marker_color=color,
                                     opacity=0.72, nbinsx=35))
    fig_e.add_vline(x=0, line_color="white", line_dash="dash", line_width=1)
    fig_e.update_layout(**PL, barmode="overlay", title="Overlapping Error Distributions", height=360)
    st.plotly_chart(fig_e, use_container_width=True)

    st.markdown('<div class="section-divider">Export</div>', unsafe_allow_html=True)
    out = pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"),
        "Actual": act.round(4), "LSTM": fc.round(4),
        "LP": lp.round(4), "CP": cp.round(4),
        "LP_Delta": (lp-fc).round(4), "CP_Delta": (cp-fc).round(4),
    })
    st.download_button("⬇ Download Results CSV",
                       out.to_csv(index=False).encode(),
                       "AAPL_guardrail_results.csv", "text/csv",
                       use_container_width=True)
