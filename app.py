"""Portfolio Optimizer — Streamlit edition.

Markowitz mean-variance optimization. Enter assets (expected return, volatility,
correlations) and get the efficient frontier, max-Sharpe (tangency) portfolio,
minimum-variance portfolio, the capital market line, a Monte Carlo cloud, and the
optimal weights. Same math as the HTML version, done with numpy.

Run:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st

COLORS = ["#43e0c0", "#5b8cff", "#ffcc66", "#ff6b7a", "#a78bfa", "#4ade80", "#f472b6", "#38bdf8"]

SAMPLE = pd.DataFrame({
    "Asset": ["US Stocks", "Intl Stocks", "Bonds", "Real Estate", "Gold"],
    "Expected Return %": [9.5, 8.0, 4.0, 7.5, 5.0],
    "Volatility %": [16.0, 18.0, 6.0, 14.0, 15.0],
})
SAMPLE_CORR = np.array([
    [1.00, 0.80, 0.10, 0.60, 0.05],
    [0.80, 1.00, 0.15, 0.55, 0.10],
    [0.10, 0.15, 1.00, 0.20, 0.30],
    [0.60, 0.55, 0.20, 1.00, 0.25],
    [0.05, 0.10, 0.30, 0.25, 1.00],
])


# ----------------------------- mean-variance math -----------------------------
def cov_matrix(vol, corr):
    v = vol / 100.0
    return np.outer(v, v) * corr


def port_stats(w, Sigma, mu):
    ret = float(w @ mu)
    vol = float(np.sqrt(max(0.0, w @ Sigma @ w)) * 100)
    return ret, vol


def frontier_point(target, Sigma, mu):
    """Min variance for a target return, w'1=1 and w'mu=target. Allows shorting."""
    try:
        inv = np.linalg.inv(Sigma)
    except np.linalg.LinAlgError:
        return None
    ones = np.ones_like(mu)
    i_ones, i_mu = inv @ ones, inv @ mu
    A, B, C = ones @ i_ones, ones @ i_mu, mu @ i_mu
    D = A * C - B * B
    if abs(D) < 1e-12:
        return None
    lam, gam = (C - B * target) / D, (A * target - B) / D
    return lam * i_ones + gam * i_mu


def tangency(Sigma, mu, rf):
    try:
        inv = np.linalg.inv(Sigma)
    except np.linalg.LinAlgError:
        return None
    z = inv @ (mu - rf)
    s = z.sum()
    return z / s if abs(s) > 1e-12 else None


def min_variance(Sigma):
    try:
        inv = np.linalg.inv(Sigma)
    except np.linalg.LinAlgError:
        return None
    ones = np.ones(Sigma.shape[0])
    i_ones = inv @ ones
    return i_ones / i_ones.sum()


# ----------------------------- session state -----------------------------
st.set_page_config(page_title="Portfolio Optimizer", page_icon="📈", layout="wide")
if "assets" not in st.session_state:
    st.session_state.assets = SAMPLE.copy()
    st.session_state.corr = SAMPLE_CORR.copy()

st.title("📈 Portfolio Optimizer")
st.caption("Markowitz mean-variance optimization — build the efficient frontier, find the "
           "max-Sharpe and minimum-variance portfolios, and see the optimal asset weights.")

left, right = st.columns([2, 1])

# ----------------------------- inputs (left-bottom, but read first) -----------------------------
with left:
    chart_slot = st.container()          # chart rendered after we compute
    st.subheader("Assets")
    if st.button("↺ Reset to sample set"):
        st.session_state.assets = SAMPLE.copy()
        st.session_state.corr = SAMPLE_CORR.copy()
        st.rerun()

    assets = st.data_editor(
        st.session_state.assets, num_rows="dynamic", use_container_width=True,
        key="asset_editor",
        column_config={
            "Asset": st.column_config.TextColumn(width="medium"),
            "Expected Return %": st.column_config.NumberColumn(format="%.1f", step=0.25),
            "Volatility %": st.column_config.NumberColumn(format="%.1f", min_value=0.1, step=0.25),
        })
    assets = assets.dropna(subset=["Asset"]).reset_index(drop=True)
    assets["Asset"] = assets["Asset"].astype(str)
    assets["Expected Return %"] = pd.to_numeric(assets["Expected Return %"], errors="coerce").fillna(0.0)
    assets["Volatility %"] = pd.to_numeric(assets["Volatility %"], errors="coerce").fillna(1.0).clip(lower=0.1)
    st.session_state.assets = assets
    n = len(assets)

    # keep the correlation matrix sized to the asset list
    corr = st.session_state.corr
    if corr.shape[0] != n:
        new = np.eye(n)
        m = min(corr.shape[0], n)
        new[:m, :m] = corr[:m, :m]
        np.fill_diagonal(new, 1.0)
        corr = new

    if n >= 2:
        with st.expander("Correlation matrix (how assets co-move, −1 to 1)"):
            names = list(assets["Asset"])
            cdf = pd.DataFrame(corr, index=names, columns=names)
            edited = st.data_editor(cdf, use_container_width=True, key="corr_editor")
            M = edited.to_numpy(dtype=float)
            M = (M + M.T) / 2.0           # symmetrize
            np.fill_diagonal(M, 1.0)
            corr = np.clip(M, -1.0, 1.0)
    st.session_state.corr = corr
    st.caption("Returns and volatilities are your annualized assumptions. The analytic frontier "
               "allows long/short (negative weights); the random cloud is long-only.")

# ----------------------------- controls (right) -----------------------------
with right:
    st.subheader("Optimal portfolio")
    mode = st.radio("Portfolio", ["Max Sharpe", "Min Variance", "Target Return"],
                    horizontal=True, label_visibility="collapsed")
    rf = st.slider("Risk-free rate (%)", 0.0, 8.0, 4.0, 0.25)
    mu = assets["Expected Return %"].to_numpy(dtype=float)
    target = None
    if mode == "Target Return":
        lo, hi = float(mu.min()), float(mu.max())
        target = st.slider("Target return (%)", round(lo - 2, 1), round(hi + 2, 1),
                           round((lo + hi) / 2, 1), 0.25)

if n < 2:
    st.warning("Add at least two assets to run the optimizer.")
    st.stop()

# ----------------------------- compute -----------------------------
vol = assets["Volatility %"].to_numpy(dtype=float)
Sigma = cov_matrix(vol, corr)

lo, hi = mu.min() - 3, mu.max() + 3
front_w = [frontier_point(t, Sigma, mu) for t in np.linspace(lo, hi, 80)]
front = [port_stats(w, Sigma, mu) for w in front_w if w is not None]
front_df = pd.DataFrame(front, columns=["ret", "vol"]) if front else pd.DataFrame(columns=["ret", "vol"])

wT = tangency(Sigma, mu, rf)
wM = min_variance(Sigma)
tanP = (wT, *port_stats(wT, Sigma, mu)) if wT is not None else None
minP = (wM, *port_stats(wM, Sigma, mu)) if wM is not None else None

rng = np.random.default_rng(42)
cloud = []
for _ in range(1500):
    w = rng.random(n)
    if rng.random() < 0.3:
        w = w ** (1 + rng.random() * 4)
    w /= w.sum()
    cloud.append(port_stats(w, Sigma, mu))
cloud_df = pd.DataFrame(cloud, columns=["ret", "vol"])

asset_pts = pd.DataFrame({"ret": mu, "vol": vol, "name": assets["Asset"]})

if mode == "Max Sharpe":
    sel = tanP
elif mode == "Min Variance":
    sel = minP
else:
    w = frontier_point(target, Sigma, mu)
    sel = (w, *port_stats(w, Sigma, mu)) if w is not None else None

# ----------------------------- KPIs + weights (right) -----------------------------
with right:
    if sel is not None:
        w_sel, r_sel, v_sel = sel
        sharpe = (r_sel - rf) / v_sel if v_sel else 0.0
        k1, k2 = st.columns(2)
        k1.metric("Expected return", f"{r_sel:.2f}%")
        k2.metric("Volatility", f"{v_sel:.2f}%")
        k3, k4 = st.columns(2)
        k3.metric("Sharpe ratio", f"{sharpe:.2f}")
        k4.metric("Risk-free", f"{rf:.1f}%", delta_color="off")

        st.markdown("**Optimal weights**")
        wdf = pd.DataFrame({"Asset": assets["Asset"], "Weight": w_sel * 100})
        bars = (alt.Chart(wdf)
                .mark_bar()
                .encode(x=alt.X("Weight:Q", title="Weight %"),
                        y=alt.Y("Asset:N", sort="-x", title=None),
                        color=alt.condition(alt.datum.Weight < 0,
                                            alt.value("#ff6b7a"), alt.value("#43e0c0")),
                        tooltip=["Asset", alt.Tooltip("Weight", format=".1f")]))
        st.altair_chart(bars.properties(height=28 * n + 20), use_container_width=True)
    else:
        st.error("Covariance matrix is singular for this input — adjust correlations.")

# ----------------------------- scatter chart (left) -----------------------------
with chart_slot:
    st.subheader("Risk / return space")
    layers = []
    layers.append(alt.Chart(cloud_df).mark_circle(size=12, color="#64748b", opacity=0.3)
                  .encode(x="vol:Q", y="ret:Q"))
    if not front_df.empty:
        layers.append(alt.Chart(front_df).mark_line(color="#43e0c0", strokeWidth=2.5)
                      .encode(x="vol:Q", y="ret:Q"))
    if tanP is not None:
        slope = (tanP[1] - rf) / tanP[2]
        vmax = float(max(cloud_df["vol"].max(), asset_pts["vol"].max())) * 1.05
        cml = pd.DataFrame({"vol": [0, vmax], "ret": [rf, rf + slope * vmax]})
        layers.append(alt.Chart(cml).mark_line(color="#ffcc66", strokeDash=[5, 5], opacity=0.6)
                      .encode(x="vol:Q", y="ret:Q"))
    layers.append(alt.Chart(asset_pts).mark_point(size=90, color="#ffffff", filled=True)
                  .encode(x=alt.X("vol:Q", title="Volatility (risk) %"),
                          y=alt.Y("ret:Q", title="Expected return %"),
                          tooltip=["name", alt.Tooltip("ret", format=".2f"),
                                   alt.Tooltip("vol", format=".2f")]))
    layers.append(alt.Chart(asset_pts).mark_text(dy=-12, color="#b9c6d3", fontSize=11)
                  .encode(x="vol:Q", y="ret:Q", text="name:N"))
    if minP is not None:
        layers.append(alt.Chart(pd.DataFrame({"vol": [minP[2]], "ret": [minP[1]]}))
                      .mark_point(size=180, color="#5b8cff", filled=True, stroke="#0b0f14", strokeWidth=2)
                      .encode(x="vol:Q", y="ret:Q"))
    if tanP is not None:
        layers.append(alt.Chart(pd.DataFrame({"vol": [tanP[2]], "ret": [tanP[1]]}))
                      .mark_point(size=200, color="#ffcc66", filled=True, stroke="#0b0f14", strokeWidth=2)
                      .encode(x="vol:Q", y="ret:Q"))
    st.altair_chart(alt.layer(*layers).properties(height=380).interactive(),
                    use_container_width=True)
    st.caption("🟢 efficient frontier · 🟡 max-Sharpe (tangency) · 🔵 min-variance · "
               "gray = random long-only portfolios · white = individual assets · "
               "dashed gold = capital market line")
