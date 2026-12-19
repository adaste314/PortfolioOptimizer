# Portfolio Optimizer 📈

Markowitz **mean-variance optimization** with two front-ends:

- **Streamlit app (`app.py`):** a *real, stock-by-stock* portfolio tool. Enter your actual
  holdings (ticker + shares), and it pulls live price history from Yahoo Finance and
  computes every input from the data.
- **Browser app (`index.html`):** a zero-install *what-if sandbox* where you type abstract
  asset assumptions (return, volatility, correlations) by hand. Good for quick scenarios
  without any data pull.

Both compute the same things: the **efficient frontier**, the **max-Sharpe (tangency)
portfolio**, the **minimum-variance portfolio**, a dial-in **target-return portfolio**,
the **capital market line**, and the **optimal weights**.

## Run it

**Streamlit (recommended, real stock data):**
```bash
pip install -r requirements.txt
streamlit run app.py
```

**Browser (zero install, manual assumptions):**
```bash
open index.html        # or double-click index.html in Finder
```

## Using the Streamlit app
1. In the sidebar, enter your holdings one row per stock: **ticker** (AAPL, MSFT, NVDA...)
   and **shares** (fractional OK). Add or remove rows freely.
2. Pick a **history window** (6mo to 5y) and click **Analyze portfolio**.
3. It fetches prices and shows:
   - your **current portfolio**: total value, expected return, volatility, Sharpe, and a
     per-stock table (price, value, weight, annualized return, annualized vol);
   - a **risk/return chart**: the efficient frontier, max-Sharpe and min-variance points,
     each stock, the capital market line, and **your portfolio** as a pink diamond;
   - the **optimal weights** vs your current weights, side by side;
   - **suggested trades** (shares and dollars) to rebalance toward the optimal mix.
4. Dial the **risk-free rate**, switch between **Max Sharpe / Min Variance / Target Return**,
   or flip expected returns from **historical** to **your own forecast** (an editable table).
   Historical mean returns are noisy, so forward views often make more sense.

## How the math works
Everything is derived from daily returns of real prices:

- **Expected return** μ = mean daily return × 252 (annualized), or your own forecast.
- **Covariance** Σ = sample covariance of daily returns × 252 (annualized); volatility is
  √diag(Σ). No hand-entered correlations; they come straight from the data.
- **Efficient frontier:** for each target return, minimize wᵀΣw subject to wᵀ1 = 1 and
  wᵀμ = target, solved via the Lagrangian (A, B, C, D constants). Allows long/short.
- **Tangency portfolio:** w ∝ Σ⁻¹(μ − r_f), normalized. Maximizes the Sharpe ratio.
- **Minimum-variance:** w = Σ⁻¹1 / (1ᵀΣ⁻¹1).
- **Sharpe ratio** = (return − risk-free) / volatility.

## Verification
`verify_math.py` runs 27 checks: the closed-form min-variance, frontier, and tangency
solutions are validated against an independent scipy optimizer, plus first-principles
identities (two-fund theorem, capital-market-line optimality, the variance parabola),
annualization, edge cases, and trade reconciliation. Run `python verify_math.py`.

> ⚠️ Educational tool, not investment advice. Historical returns are poor predictors of
> future returns, and the optimizer permits short positions (negative weights).
