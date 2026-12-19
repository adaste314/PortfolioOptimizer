"""Portfolio Optimizer, Streamlit edition (real stock-by-stock).

Enter your actual holdings ticker-by-ticker (symbol + shares). The app pulls real
price history from Yahoo Finance and computes everything from the data: each stock's
annualized expected return and volatility, the full covariance matrix, your current
portfolio's risk/return, the Markowitz efficient frontier, the max-Sharpe (tangency)
and minimum-variance portfolios, and the trades to get from where you are to optimal.

Run:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Portfolio Optimizer", page_icon="📈", layout="wide")

# ----------------------------- mean-variance math -----------------------------
# Convention: mu in percent (annualized return %), Sigma in percent^2 (annualized),
# so port_stats returns (return %, volatility %).
def port_stats(w, Sigma, mu):
    ret = float(w @ mu)
    vol = float(np.sqrt(max(0.0, w @ Sigma @ w)))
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
    """Max-Sharpe (tangency) portfolio: w ∝ Σ⁻¹(μ − rf·1), normalized to sum 1.

    Valid only when s = 1ᵀΣ⁻¹(μ − rf) > 0, i.e. the risk-free rate is below the global
    minimum-variance return. When s ≤ 0 the capital market line can't be tangent to the
    upper frontier and no max-Sharpe portfolio exists, so return None rather than the
    sign-flipped inefficient point the raw formula would give.
    """
    try:
        inv = np.linalg.inv(Sigma)
    except np.linalg.LinAlgError:
        return None
    z = inv @ (mu - rf)
    s = z.sum()
    return z / s if s > 1e-12 else None


def min_variance(Sigma):
    try:
        inv = np.linalg.inv(Sigma)
    except np.linalg.LinAlgError:
        return None
    ones = np.ones(Sigma.shape[0])
    i_ones = inv @ ones
    return i_ones / i_ones.sum()


# ----------------------------- data -----------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_prices(tickers, period):
    df = yf.download(list(tickers), period=period, auto_adjust=True, progress=False)["Close"]
    if isinstance(df, pd.Series):          # single ticker
        df = df.to_frame(tickers[0])
    return df.dropna(axis=1, how="all")    # drop tickers that returned nothing


def analyze(prices):
    rets = prices.pct_change().dropna(how="any")
    mu = rets.mean() * 252 * 100                      # annualized return, %
    Sigma = rets.cov() * 252 * 1e4                    # annualized covariance, %^2
    vol = pd.Series(np.sqrt(np.diag(Sigma.to_numpy())), index=Sigma.index)
    return mu, Sigma, vol, prices.iloc[-1]


DEFAULT = pd.DataFrame({
    "Ticker": ["AAPL", "MSFT", "NVDA", "AMZN", "JPM", "KO"],
    "Shares": [15.0, 10.0, 12.0, 8.0, 20.0, 40.0],
})
PERIODS = {"6 months": "6mo", "1 year": "1y", "2 years": "2y", "3 years": "3y", "5 years": "5y"}

if "holdings" not in st.session_state:
    st.session_state.holdings = DEFAULT.copy()

# ----------------------------- header -----------------------------
st.title("📈 Portfolio Optimizer")
st.caption("Enter your holdings stock-by-stock. Returns, volatility, and correlations are "
           "computed from real Yahoo Finance price history, no guesswork.")

# ----------------------------- holdings input -----------------------------
with st.sidebar:
    st.header("Your holdings")
    st.caption("Add one row per stock. Shares can be fractional.")
    holdings = st.data_editor(
        st.session_state.holdings, num_rows="dynamic", use_container_width=True,
        key="holdings_editor", hide_index=True,
        column_config={
            "Ticker": st.column_config.TextColumn("Ticker", width="small"),
            "Shares": st.column_config.NumberColumn("Shares", format="%.2f", min_value=0.0, step=1.0),
        })
    period_label = st.selectbox("History window", list(PERIODS), index=2,
                                help="How much price history to compute returns/risk from.")
    run = st.button("📊 Analyze portfolio", type="primary", use_container_width=True)
    st.divider()
    st.subheader("Assumptions")
    rf = st.slider("Risk-free rate (%)", 0.0, 8.0, 4.0, 0.25)
    ret_basis = st.radio("Expected-return basis", ["Historical (from prices)", "My own forecast"],
                         help="Historical mean returns are noisy predictors. Switch to enter "
                              "your own forward return views.")

# clean + persist holdings
holdings = holdings.dropna(subset=["Ticker"]).copy()
holdings["Ticker"] = holdings["Ticker"].astype(str).str.strip().str.upper()
holdings = holdings[holdings["Ticker"] != ""]
holdings["Shares"] = pd.to_numeric(holdings["Shares"], errors="coerce").fillna(0.0)
holdings = holdings.groupby("Ticker", as_index=False)["Shares"].sum()
st.session_state.holdings = holdings

if run:
    st.session_state.pop("mu_override", None)   # reset manual forecasts on a fresh pull
    tickers = tuple(holdings["Ticker"])
    if len(tickers) < 2:
        st.error("Add at least two tickers.")
        st.stop()
    with st.spinner(f"Fetching {len(tickers)} tickers…"):
        try:
            prices = fetch_prices(tickers, PERIODS[period_label])
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not fetch price data: {e}")
            st.stop()
    valid = list(prices.columns)
    dropped = [t for t in tickers if t not in valid]
    if dropped:
        st.warning(f"No data for: {', '.join(dropped)} (skipped). Check the symbols.")
    if len(valid) < 2:
        st.error("Need at least two valid tickers with price history.")
        st.stop()
    mu, Sigma, vol, last = analyze(prices)
    st.session_state.data = dict(
        valid=valid, mu=mu, Sigma=Sigma, vol=vol, last=last,
        period=period_label, start=str(prices.index[0].date()), end=str(prices.index[-1].date()))

if "data" not in st.session_state:
    st.info("👈 Enter your holdings in the sidebar and click **Analyze portfolio** to begin.")
    st.stop()

# ----------------------------- pull computed data -----------------------------
d = st.session_state.data
valid = d["valid"]
mu_hist = d["mu"][valid].to_numpy(dtype=float)
Sigma = d["Sigma"].loc[valid, valid].to_numpy(dtype=float)
vol = d["vol"][valid].to_numpy(dtype=float)
last = d["last"][valid].to_numpy(dtype=float)

shares = (holdings.set_index("Ticker")["Shares"].reindex(valid).fillna(0.0)).to_numpy(dtype=float)
value = shares * last
total = value.sum()
w_cur = value / total if total > 0 else np.ones(len(valid)) / len(valid)

# expected returns: historical or user forecast
if ret_basis.startswith("My own"):
    base = st.session_state.get("mu_override")
    if base is None or len(base) != len(valid):
        base = {t: round(float(m), 1) for t, m in zip(valid, mu_hist)}
    st.subheader("Your expected-return forecasts")
    fdf = pd.DataFrame({"Ticker": valid, "Expected Return %": [base[t] for t in valid]})
    edited = st.data_editor(fdf, hide_index=True, use_container_width=True, key="forecast_editor",
                            column_config={"Ticker": st.column_config.TextColumn(disabled=True),
                                           "Expected Return %": st.column_config.NumberColumn(format="%.1f", step=0.5)})
    st.session_state.mu_override = {r.Ticker: float(r._2) for r in edited.itertuples()}
    mu = np.array([st.session_state.mu_override[t] for t in valid])
else:
    mu = mu_hist

st.caption(f"History window: **{d['period']}** ({d['start']} → {d['end']}) · prices as of {d['end']}")

# ----------------------------- optimization -----------------------------
wT, wM = tangency(Sigma, mu, rf), min_variance(Sigma)
tanP = (wT, *port_stats(wT, Sigma, mu)) if wT is not None else None
minP = (wM, *port_stats(wM, Sigma, mu)) if wM is not None else None
cur_ret, cur_vol = port_stats(w_cur, Sigma, mu)

# Efficient frontier = the UPPER branch of the Markowitz bullet only: target returns at or
# above the minimum-variance return. (Including the lower, inefficient branch makes the line
# fold back on itself.) Points are ordered by target return so the curve draws smoothly.
# The upper target is chosen so the curve reaches roughly the widest-volatility stock, so the
# frontier visibly sweeps the plot instead of ending in a tiny stub.
r_mv = minP[1] if minP is not None else float(mu.min())
try:
    _inv = np.linalg.inv(Sigma); _ones = np.ones(len(mu))
    A_, B_, C_ = _ones @ _inv @ _ones, _ones @ _inv @ mu, mu @ _inv @ mu
    D_ = A_ * C_ - B_ * B_
    v_span = max(float(vol.max()), cur_vol, tanP[2] if tanP else 0) * 1.03  # target vol to reach
    disc = B_ * B_ - A_ * (C_ - D_ * v_span ** 2)
    r_hi = (B_ + np.sqrt(disc)) / A_ if disc > 0 and A_ > 0 else float(mu.max()) + 5
except np.linalg.LinAlgError:
    r_hi = float(mu.max()) + 5
r_hi = max(r_hi, r_mv + 1)
targets = np.linspace(r_mv, r_hi, 80)
front = [port_stats(w, Sigma, mu) for w in (frontier_point(t, Sigma, mu) for t in targets) if w is not None]
front_df = pd.DataFrame(front, columns=["ret", "vol"]).reset_index().rename(columns={"index": "order"})

# ----------------------------- current portfolio -----------------------------
st.subheader("Your current portfolio")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Total value", f"${total:,.0f}")
m2.metric("Expected return", f"{cur_ret:.2f}%")
m3.metric("Volatility (risk)", f"{cur_vol:.2f}%")
m4.metric("Sharpe ratio", f"{(cur_ret-rf)/cur_vol:.2f}" if cur_vol else "n/a")

tbl = pd.DataFrame({
    "Ticker": valid, "Shares": shares, "Price": last, "Value": value,
    "Weight %": w_cur * 100, "Ann. Return %": mu, "Ann. Vol %": vol,
}).sort_values("Value", ascending=False)
st.dataframe(tbl, hide_index=True, use_container_width=True, column_config={
    "Price": st.column_config.NumberColumn(format="$%.2f"),
    "Value": st.column_config.NumberColumn(format="$%.0f"),
    "Weight %": st.column_config.NumberColumn(format="%.1f"),
    "Ann. Return %": st.column_config.NumberColumn(format="%.1f"),
    "Ann. Vol %": st.column_config.NumberColumn(format="%.1f"),
})

# ----------------------------- target portfolio choice -----------------------------
st.subheader("Optimal portfolio")
c1, c2 = st.columns([2, 1])
mode = c1.radio("Target", ["Max Sharpe", "Min Variance", "Target Return"], horizontal=True)
target = None
if mode == "Target Return":
    # restrict to the efficient branch: targets at or above the min-variance return
    t_lo = round(float(minP[1]), 1) if minP is not None else round(float(mu.min()), 1)
    t_hi = round(float(mu.max()) + 5, 1)
    t_default = min(max(round(float(cur_ret), 1), t_lo), t_hi)
    target = c2.slider("Target return (%)", t_lo, t_hi, t_default, 0.25,
                       help="Range covers the efficient frontier only (≥ the "
                            "minimum-variance return).")

if mode == "Max Sharpe":
    sel = tanP
elif mode == "Min Variance":
    sel = minP
else:
    w = frontier_point(target, Sigma, mu)
    sel = (w, *port_stats(w, Sigma, mu)) if w is not None else None

# ----------------------------- chart + weights -----------------------------
chart_col, w_col = st.columns([3, 2])

with chart_col:
    stock_pts = pd.DataFrame({"vol": vol, "ret": mu, "Ticker": valid})
    # axis bounds driven by the real data (stocks + frontier + markers), NOT the CML, so the
    # capital market line can't stretch the scale and shrink the frontier to a stub.
    vols_all = list(stock_pts["vol"]) + list(front_df["vol"]) + [cur_vol]
    rets_all = list(stock_pts["ret"]) + list(front_df["ret"]) + [cur_ret, rf]
    for p in (minP, tanP):
        if p is not None:
            vols_all.append(p[2]); rets_all.append(p[1])
    xlo, xhi = max(0.0, min(vols_all) - 3), max(vols_all) * 1.05
    ylo, yhi = min(rets_all) - 3, max(rets_all) + 3
    # fixed domains + per-mark clip=True: overflow (e.g. the CML) is clipped to the viewport
    # without distorting line slopes. (clamp=True would drag endpoints to the edge, so don't.)
    xscale = alt.Scale(domain=[xlo, xhi], nice=False)
    yscale = alt.Scale(domain=[ylo, yhi], nice=False)
    X = alt.X("vol:Q", title="Volatility (risk) %", scale=xscale)
    Y = alt.Y("ret:Q", title="Expected return %", scale=yscale)

    layers = []
    if not front_df.empty:
        layers.append(alt.Chart(front_df).mark_line(color="#43e0c0", strokeWidth=3, clip=True)
                      .encode(x=X, y=Y, order="order:Q"))
    if tanP is not None:
        slope = (tanP[1] - rf) / tanP[2]
        cml = pd.DataFrame({"vol": [0, xhi], "ret": [rf, rf + slope * xhi]})
        layers.append(alt.Chart(cml).mark_line(color="#ffcc66", strokeDash=[5, 5],
                      opacity=0.6, clip=True).encode(x=X, y=Y))
    layers.append(alt.Chart(stock_pts).mark_point(size=90, color="#ffffff", filled=True, clip=True)
                  .encode(x=X, y=Y, tooltip=["Ticker", alt.Tooltip("ret", format=".1f"),
                                             alt.Tooltip("vol", format=".1f")]))
    layers.append(alt.Chart(stock_pts).mark_text(dy=-11, color="#b9c6d3", fontSize=11, clip=True)
                  .encode(x=X, y=Y, text="Ticker:N"))
    def marker(p, color, size):
        return (alt.Chart(pd.DataFrame({"vol": [p[2]], "ret": [p[1]]}))
                .mark_point(size=size, color=color, filled=True, stroke="#0b0f14",
                            strokeWidth=2, clip=True).encode(x=X, y=Y))
    if minP is not None: layers.append(marker(minP, "#5b8cff", 180))
    if tanP is not None: layers.append(marker(tanP, "#ffcc66", 200))
    layers.append(alt.Chart(pd.DataFrame({"vol": [cur_vol], "ret": [cur_ret]}))
                  .mark_point(size=220, shape="diamond", color="#f472b6", filled=True,
                              stroke="#0b0f14", strokeWidth=2, clip=True).encode(x=X, y=Y))
    st.altair_chart(alt.layer(*layers).properties(height=420), use_container_width=True)
    st.caption("🟢 efficient frontier · 🟡 max-Sharpe · 🔵 min-variance · 🔷 your portfolio (pink diamond) · "
               "⚪ individual stocks · dashed gold = capital market line")

with w_col:
    if sel is None:
        if mode == "Max Sharpe" and tanP is None and minP is not None:
            st.warning(
                f"No max-Sharpe (tangency) portfolio exists: the risk-free rate "
                f"({rf:.1f}%) is at or above this portfolio's minimum-variance return "
                f"({minP[1]:.1f}%). Lower the risk-free rate, or use **Min Variance** / "
                f"**Target Return**.")
        else:
            st.error("Covariance matrix is singular. Try a longer history window or fewer "
                     "overlapping/duplicate stocks.")
    else:
        w_opt, r_opt, v_opt = sel
        k1, k2 = st.columns(2)
        k1.metric("Expected return", f"{r_opt:.2f}%", f"{r_opt-cur_ret:+.2f} vs current")
        k2.metric("Volatility", f"{v_opt:.2f}%", f"{v_opt-cur_vol:+.2f} vs current", delta_color="inverse")
        st.metric("Sharpe ratio", f"{(r_opt-rf)/v_opt:.2f}",
                  f"{(r_opt-rf)/v_opt-(cur_ret-rf)/cur_vol:+.2f} vs current" if cur_vol else None)

        comp = pd.concat([
            pd.DataFrame({"Ticker": valid, "Weight": w_cur * 100, "Kind": "Current"}),
            pd.DataFrame({"Ticker": valid, "Weight": w_opt * 100, "Kind": "Optimal"}),
        ])
        bars = (alt.Chart(comp).mark_bar()
                .encode(y=alt.Y("Ticker:N", title=None, sort="-x"),
                        x=alt.X("Weight:Q", title="Weight %"),
                        yOffset="Kind:N",
                        color=alt.Color("Kind:N", scale=alt.Scale(domain=["Current", "Optimal"],
                                        range=["#64748b", "#43e0c0"]), legend=alt.Legend(orient="top", title=None)),
                        tooltip=["Ticker", "Kind", alt.Tooltip("Weight", format=".1f")]))
        st.altair_chart(bars.properties(height=max(200, 46 * len(valid))), use_container_width=True)

# ----------------------------- suggested trades -----------------------------
if sel is not None and total > 0:
    w_opt = sel[0]
    target_val = w_opt * total
    delta_val = target_val - value
    delta_sh = delta_val / last
    trades = pd.DataFrame({
        "Ticker": valid,
        "Action": np.where(delta_sh > 0.01, "BUY", np.where(delta_sh < -0.01, "SELL", "hold")),
        "Shares Δ": delta_sh, "$ Δ": delta_val,
        "Current %": w_cur * 100, "Target %": w_opt * 100,
    })
    with st.expander("💸 Suggested trades to reach the optimal portfolio"):
        st.caption("Rebalancing at current prices. Negative weights mean a short position.")
        st.dataframe(trades.sort_values("$ Δ"), hide_index=True, use_container_width=True, column_config={
            "Shares Δ": st.column_config.NumberColumn(format="%+.2f"),
            "$ Δ": st.column_config.NumberColumn(format="$%+,.0f"),
            "Current %": st.column_config.NumberColumn(format="%.1f"),
            "Target %": st.column_config.NumberColumn(format="%.1f"),
        })

st.caption("⚠️ Educational tool. Expected returns from historical data are noisy; the "
           "optimizer allows short positions (negative weights). Not investment advice.")
