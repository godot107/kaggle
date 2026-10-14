# retail-pricing — Claude notes

Causal price elasticity → margin-maximizing price on the Suddharshan/Olist panel (52 products, ≤ 20 months).
Trello #78. Kaggle kernel `williemaize/retail-pricing-optimization` is **public**.

## Run
```bash
source ~/workspace/.venv/bin/activate      # shared venv (linearmodels, statsmodels, sklearn, doubleml)
pytest -q
python -m src.elasticity                   # spec grid, ~2 min (double ML + Anderson-Rubin grid)
python notebooks/build.py && jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
python kaggle/build.py                     # regenerates the self-contained Kaggle notebook
```

## Decisions (2026-10-13 rework)
- **Identification is within-product.** 97% of log-price variance is between products; anything without
  product effects (naive OLS, pooled IV) is biased toward zero for the same reason.
- **`customers` is a bad control** (category buyer count from the same sales; corr 0.99 with category units).
  Not in `CONTROLS`. Month fixed effects handle market-wide demand.
- **Report clustered first-stage F** via `cluster_wald_f`, never linearmodels' `first_stage.diagnostics['f.stat']`
  (chi2, unclustered: read 18 where the clustered F is 5). With product effects the competitor-price IV is weak;
  read its Anderson-Rubin interval, which is uninformative.
- **Planning elasticity:** double ML ≈ −2.2 (hand-written; matches `doubleml` to 2 decimals). Decisions use the
  regret table across −1.35 … −3.6, not one number.
- **Kaggle notebook** uses statsmodels + scikit-learn only (the stock image lacks linearmodels/doubleml);
  2SLS with clustered SEs is written by hand there. `kaggle/build.py` is fully self-contained and idempotent;
  edit it, not the .ipynb.
- **pandas 3 `to_datetime` segfault** in the shared venv: keep the integer month index `year*12+month`.

## Next
- v2: dunnhumby *Breakfast at the Frat* (weekly store prices, feature/display/TPR flags). Download needs the user
  to sign up and accept dunnhumby's terms on their site first.
