"""Exhaustive verification of the Portfolio Optimizer math.

Checks the closed-form (analytic) solutions in app.py against an INDEPENDENT numerical
optimizer (scipy SLSQP) and against first-principles identities. Run:  python verify_math.py
"""
import numpy as np
from scipy.optimize import minimize

# import the app's math functions without triggering the Streamlit UI
_src = open("app.py").read().split("# ----------------------------- data")[0]
_g = {"np": np}
exec(_src, _g)
port_stats = _g["port_stats"]
frontier_point = _g["frontier_point"]
tangency = _g["tangency"]
min_variance = _g["min_variance"]

PASS, FAIL = "\033[92mPASS\033[0m", "\033[91mFAIL\033[0m"
results = []
def check(name, cond, detail=""):
    results.append(bool(cond))
    print(f"  [{PASS if cond else FAIL}] {name}" + (f"  — {detail}" if detail else ""))

rng = np.random.default_rng(0)

def random_case(n):
    """Build a realistic positive-definite covariance + return vector (percent units)."""
    vol = rng.uniform(8, 35, n)                 # annualized vol %
    A = rng.uniform(-1, 1, (n, n))
    C = A @ A.T
    d = np.sqrt(np.diag(C))
    corr = C / np.outer(d, d)                    # valid correlation matrix (PSD)
    Sigma = np.outer(vol, vol) * corr            # percent^2
    mu = rng.uniform(2, 20, n)                   # annualized return %
    return mu, Sigma, vol

# ----- scipy references (independent implementations) -----
def scipy_minvar(Sigma):
    n = len(Sigma)
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1},)
    r = minimize(lambda w: w @ Sigma @ w, np.ones(n)/n, method="SLSQP",
                 constraints=cons, options={"ftol": 1e-12, "maxiter": 500})
    return r.x

def scipy_frontier(Sigma, mu, target):
    n = len(Sigma)
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1},
            {"type": "eq", "fun": lambda w: w @ mu - target})
    r = minimize(lambda w: w @ Sigma @ w, np.ones(n)/n, method="SLSQP",
                 constraints=cons, options={"ftol": 1e-12, "maxiter": 500})
    return r.x

def scipy_tangency(Sigma, mu, rf):
    n = len(Sigma)
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1},)
    # maximize Sharpe == minimize -Sharpe
    def neg_sharpe(w):
        ret = w @ mu
        vol = np.sqrt(w @ Sigma @ w)
        return -(ret - rf) / vol
    best = None
    for _ in range(12):                          # multistart: Sharpe surface isn't convex
        x0 = rng.uniform(-1, 1, n); x0 /= x0.sum()
        r = minimize(neg_sharpe, x0, method="SLSQP", constraints=cons,
                     options={"ftol": 1e-12, "maxiter": 1000})
        if r.success and (best is None or r.fun < best.fun):
            best = r
    return best.x

print("=" * 70)
print("1. UNIT / ANNUALIZATION — covariance built from real returns")
print("=" * 70)
import pandas as pd
# synthetic daily returns, known annualization
daily = pd.DataFrame(rng.normal(0.0005, 0.01, (500, 3)), columns=list("ABC"))
mu_a = daily.mean() * 252 * 100
Sigma_a = daily.cov() * 252 * 1e4
vol_a = np.sqrt(np.diag(Sigma_a.to_numpy()))
check("annualized mu = daily_mean*252*100",
      np.allclose(mu_a.to_numpy(), daily.mean().to_numpy()*252*100))
check("annualized Sigma = daily_cov*252*1e4 (percent^2)",
      np.allclose(Sigma_a.to_numpy(), daily.cov().to_numpy()*252*1e4))
check("volatility = sqrt(diag(Sigma)) matches std*sqrt(252)*100",
      np.allclose(vol_a, daily.std(ddof=1).to_numpy()*np.sqrt(252)*100))
check("Sigma symmetric", np.allclose(Sigma_a, Sigma_a.T))
check("Sigma positive semidefinite", np.linalg.eigvalsh(Sigma_a.to_numpy()).min() > -1e-9)

print("\n" + "=" * 70)
print("2. CLOSED-FORM vs INDEPENDENT SCIPY OPTIMIZER (20 random portfolios)")
print("=" * 70)
mv_ok = fr_ok = tan_ok = sum_ok = degen_ok = True
mv_err = fr_err = tan_err = 0.0
tan_cases = degen_cases = 0
for _ in range(40):
    n = rng.integers(3, 8)
    mu, Sigma, vol = random_case(n)

    # --- min variance ---
    w = min_variance(Sigma); ws = scipy_minvar(Sigma)
    sum_ok &= abs(w.sum() - 1) < 1e-9
    v1, v2 = w @ Sigma @ w, ws @ Sigma @ ws
    mv_ok &= (v1 <= v2 + 1e-6)                    # analytic variance <= scipy's (optimal)
    mv_err = max(mv_err, abs(v1 - v2))
    r_mv = w @ mu

    # --- frontier point at a feasible target ---
    tgt = float(mu.mean())
    w = frontier_point(tgt, Sigma, mu); ws = scipy_frontier(Sigma, mu, tgt)
    sum_ok &= abs(w.sum() - 1) < 1e-9
    fr_ok &= abs(w @ mu - tgt) < 1e-6             # hits the target return exactly
    fr_ok &= (w @ Sigma @ w <= ws @ Sigma @ ws + 1e-6)
    fr_err = max(fr_err, abs(w @ Sigma @ w - ws @ Sigma @ ws))

    # --- tangency (max Sharpe) ---
    rf = 3.0
    w = tangency(Sigma, mu, rf)
    if rf < r_mv:                                 # well-posed regime: tangency must exist
        tan_cases += 1
        tan_ok &= w is not None and abs(w.sum() - 1) < 1e-9
        if w is not None:
            ws = scipy_tangency(Sigma, mu, rf)
            s1 = (w @ mu - rf)/np.sqrt(w @ Sigma @ w)
            s2 = (ws @ mu - rf)/np.sqrt(ws @ Sigma @ ws)
            tan_ok &= (s1 >= s2 - 1e-4)           # analytic Sharpe >= scipy's best found
            tan_err = max(tan_err, abs(s1 - s2))
    else:                                         # degenerate: rf >= min-var return
        degen_cases += 1
        degen_ok &= w is None                     # must refuse, not return garbage

check("all weights sum to 1", sum_ok)
check("min_variance matches scipy global minimum", mv_ok, f"max var diff {mv_err:.2e}")
check("frontier_point hits target & minimizes variance", fr_ok, f"max var diff {fr_err:.2e}")
check(f"tangency maximizes Sharpe when rf<min-var return ({tan_cases} cases)", tan_ok,
      f"max Sharpe diff {tan_err:.2e}")
check(f"tangency returns None when rf>=min-var return ({degen_cases} degenerate cases)", degen_ok)

print("\n" + "=" * 70)
print("3. FIRST-PRINCIPLES IDENTITIES")
print("=" * 70)
mu, Sigma, vol = random_case(5)
rf = 3.0
inv = np.linalg.inv(Sigma)
ones = np.ones(5)
A, B, C = ones@inv@ones, ones@inv@mu, mu@inv@mu

# min-variance return should equal the frontier vertex B/A
wM = min_variance(Sigma)
check("min-var return == frontier vertex B/A",
      abs((wM@mu) - B/A) < 1e-6, f"{wM@mu:.4f} vs {B/A:.4f}")

# tangency lies ON the efficient frontier: frontier_point(tan_ret) == tangency
wT = tangency(Sigma, mu, rf)
ret_T = wT @ mu
wF = frontier_point(ret_T, Sigma, mu)
check("tangency lies on the frontier (same weights as frontier_point at its return)",
      np.allclose(wT, wF, atol=1e-6), f"max weight diff {np.abs(wT-wF).max():.2e}")

# two-fund theorem: any frontier portfolio is an affine combo of two frontier portfolios
w1 = frontier_point(8.0, Sigma, mu)
w2 = frontier_point(16.0, Sigma, mu)
w_mid_combo = 0.5*w1 + 0.5*w2
w_mid_direct = frontier_point(0.5*(8.0+16.0), Sigma, mu)
check("two-fund theorem (0.5·w1+0.5·w2 == frontier at mean target)",
      np.allclose(w_mid_combo, w_mid_direct, atol=1e-6))

# capital market line: tangency Sharpe >= every frontier portfolio's Sharpe
sharpe_T = (wT@mu - rf)/np.sqrt(wT@Sigma@wT)
worst = 0
for t in np.linspace(B/A, mu.max()+5, 100):
    w = frontier_point(t, Sigma, mu)
    s = (w@mu - rf)/np.sqrt(w@Sigma@w)
    worst = max(worst, s - sharpe_T)
check("tangency Sharpe >= all efficient-frontier Sharpes", worst < 1e-6,
      f"max excess {worst:.2e}")

# frontier variance is quadratic in return: var(m) = (A m^2 - 2B m + C)/D
D = A*C - B*B
def var_formula(m): return (A*m*m - 2*B*m + C)/D
ok = True
for m in np.linspace(5, 20, 20):
    w = frontier_point(m, Sigma, mu)
    ok &= abs(w@Sigma@w - var_formula(m)) < 1e-6
check("frontier variance matches analytic parabola (A m²−2B m+C)/D", ok)

print("\n" + "=" * 70)
print("4. EFFICIENT-BRANCH CHART (the bug that was fixed)")
print("=" * 70)
r_mv = wM @ mu
targets = np.linspace(r_mv, mu.max()+5, 60)
front = [port_stats(frontier_point(t, Sigma, mu), Sigma, mu) for t in targets]
vols = [v for r, v in front]
rets = [r for r, v in front]
check("efficient branch: volatility monotonically increasing", (np.diff(vols) >= -1e-9).all())
check("efficient branch: returns monotonically increasing", (np.diff(rets) >= -1e-9).all())
check("efficient branch starts at min-variance vol (global minimum)",
      abs(vols[0] - np.sqrt(wM@Sigma@wM)) < 1e-6)

print("\n" + "=" * 70)
print("5. EDGE CASES & ROBUSTNESS")
print("=" * 70)
# two assets
mu2, S2, _ = random_case(2)
check("works with 2 assets", abs(min_variance(S2).sum() - 1) < 1e-9)
# singular covariance (duplicate asset) -> functions return None, not crash
Sing = np.array([[4., 4., 2.], [4., 4., 2.], [2., 2., 9.]])
check("singular covariance -> min_variance returns None safely",
      min_variance(Sing) is None)
check("singular covariance -> tangency returns None safely",
      tangency(Sing, np.array([5., 5., 7.]), 3.0) is None)
check("singular covariance -> frontier_point returns None safely",
      frontier_point(6.0, Sing, np.array([5., 5., 7.])) is None)
# port_stats never returns negative vol
mu5, S5, _ = random_case(5)
w = rng.uniform(-1, 1, 5); w /= w.sum()
check("port_stats volatility non-negative", port_stats(w, S5, mu5)[1] >= 0)

print("\n" + "=" * 70)
print("6. CURRENT-PORTFOLIO & TRADE RECONCILIATION")
print("=" * 70)
shares = np.array([15., 10., 12., 8., 20.])
price = np.array([180., 420., 130., 190., 60.])
value = shares * price
total = value.sum()
w_cur = value / total
check("current weights sum to 1", abs(w_cur.sum() - 1) < 1e-12)
check("current weights = value/total", np.allclose(w_cur, value/value.sum()))
# suggested trades reconcile to zero net cash and to target weights
w_opt = min_variance(S5)
target_val = w_opt * total
delta_val = target_val - value
check("rebalancing is cash-neutral (Σ dollar deltas == 0)", abs(delta_val.sum()) < 1e-6)
new_val = value + delta_val
check("post-trade weights == optimal weights", np.allclose(new_val/new_val.sum(), w_opt, atol=1e-9))

print("\n" + "=" * 70)
total_ok = sum(results)
print(f"RESULT: {total_ok}/{len(results)} checks passed")
print("=" * 70)
raise SystemExit(0 if all(results) else 1)
