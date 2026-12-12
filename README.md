# Portfolio Optimizer 📈

Markowitz **mean-variance optimization** in the browser. Enter a set of assets with their
expected returns, volatilities, and correlations, and the tool computes:

- the **efficient frontier** (best return for each level of risk),
- the **max-Sharpe (tangency) portfolio** — the best risk-adjusted mix given a risk-free rate,
- the **minimum-variance portfolio** — the lowest-risk mix,
- a **target-return portfolio** you can dial in,
- a **Monte Carlo cloud** of 1,500 random long-only portfolios for context,
- the **capital market line** from the risk-free rate through the tangency portfolio,
- and the **optimal asset weights** for whichever portfolio you select.

## Run it — two ways

**1. Browser (zero install).** No build step, no dependencies — just open the file:

```bash
open index.html        # or double-click index.html in Finder
```

**2. Streamlit (Python).** Same math (numpy), rebuilt with editable tables, sliders, and
Altair charts:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## How it works
Classic closed-form Markowitz optimization with matrix algebra (Gauss-Jordan inversion,
all in vanilla JS):

- **Covariance** Σᵢⱼ = σᵢ · σⱼ · ρᵢⱼ
- **Efficient frontier** — for each target return, minimize wᵀΣw subject to wᵀ1 = 1 and
  wᵀμ = target, solved via the Lagrangian (A, B, C, D constants). Allows long/short.
- **Tangency portfolio** — w ∝ Σ⁻¹(μ − r_f), normalized. Maximizes the Sharpe ratio.
- **Minimum-variance** — w = Σ⁻¹1 / (1ᵀΣ⁻¹1).
- **Sharpe ratio** = (return − risk-free) / volatility.

## Using it
- Edit any asset's name, expected return, or volatility inline.
- Open **Correlation matrix** to set how assets co-move (−1 to 1).
- **Add asset** / remove with the × button (minimum two assets).
- Drag the **risk-free rate** to move the tangency point and capital market line.
- Switch between **Max Sharpe / Min Variance / Target Return** to see each optimal mix.

> Note: the analytic frontier permits short positions (negative weights show in red).
> The random cloud is long-only, so it sits inside/below the frontier — exactly as theory
> predicts.
