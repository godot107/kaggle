# Retail Pricing Optimization

Estimate the **price elasticity of demand**, correct for the fact that retailers set prices strategically,
and turn the estimate into **margin-maximizing** prices, then check whether the remaining uncertainty changes
the decision.

> Trello: Personal ML Projects → "Retail Pricing Optimization" (#78). Kaggle notebook:
> [williemaize/retail-pricing-optimization](https://www.kaggle.com/code/williemaize/retail-pricing-optimization) (public).

## The core idea

Optimize *margin* `(p − c)·q(p)`, not revenue. For constant-elasticity demand `q = A·p^ε` (ε < −1) the best
price has a closed form, **`p* = c·ε/(ε+1)`**, so everything hinges on ε. A naive `log q ~ log p` regression
gets ε badly wrong. The question is *why*, which correction to trust, and whether the answer moves prices.

## Findings (rework, 2026-10-13)

**1. The naive estimate is wrong because 97% of price variation is between products.** A towel and a console
differ in price for reasons unrelated to demand response. Only a product's own price changes over time
(3% of the variance) identify elasticity. Naive OLS and IV without product effects both lean on the 97%, so
both land near −0.15.

**2. The first version's "conflict" between fixed effects (−2.7) and IV (−0.16) was a specification
mismatch, not two rival truths.** The IV had no product effects. With them, competitor prices barely predict
own price (cluster-robust first-stage F ≈ 5, weak), and the weak-instrument-robust Anderson–Rubin interval
spans roughly −4 to beyond +4 (−5.8 without month effects): uninformative, not contradictory. (The first version reported a
first-stage F ≈ 395 for the pooled IV; that statistic ignored clustering. Clustered by product it is 42, still
strong, but the pooled IV has the between-product problem regardless.)

**3. `customers` is a bad control.** It looks like category traffic but is the category's buyer count from the
same sales (corr 0.99 with category unit sales, never above it). Controlling for it moved fixed effects from
−2.4 to −1.2. It is excluded; month fixed effects absorb market-wide demand instead.

**4. Two informative estimators agree demand is elastic.**

| Estimator | Price variation used | ε | 95% CI (clustered by product) |
|---|---|---|---|
| Naive OLS | between + within | −0.13 | −0.29 to +0.03 |
| IV, competitor prices, no product effects | between + within | −0.16 | −0.42 to +0.10 |
| Fixed effects: product | within | −2.44 | −3.19 to −1.68 |
| **Fixed effects: product + month** | within | **−2.69** | −3.62 to −1.75 |
| IV + fixed effects (product + month) | within | −1.37 | weak instrument (F ≈ 5); Anderson–Rubin ≈ −4 to beyond +4 (product effects only: −5.8 to beyond +4) |
| **Double ML, partially linear** | within | **−2.21** | −3.06 to −1.35 |

Double ML (random-forest nuisances, cross-fitted in folds grouped by product) matches the `doubleml` package
(−2.19, −3.04 to −1.35).

![Specification grid](reports/figures/specification_grid.png)

**5. The decision is robust at central cost assumptions, and the upside there is small.** The regret table
sets prices with one elasticity and scores them under another (rule: closed-form price, clipped to ±25%,
hold if ε ≥ −1; scenarios: both estimates and the edges of their intervals, −1.35 and −3.6).

| Unit cost share | Most robust rule | Its worst case | Gain if the point estimate is right |
|---|---|---|---|
| 40% | any elastic estimate (all cut to the −25% guardrail) | −14% | +10% (double ML), +26% (FE) |
| 60% | fixed effects | −5% | +0.4% (FE), +1.3% (double ML) |
| 70% | fixed effects | −7% | +3% (FE) |

![Regret table](reports/figures/regret_table.png)

At a 60% cost share, current prices are already close to optimal. The per-product counterfactual (notebook
04: about two thirds of products move, +17% margin) leans on per-product elasticities from about 13 months each,
so treat it as an optimistic bound. **Unit cost drives the answer as much as ε does**: the same estimate says
"cut" at 40% and "hold or raise" at 70%. Real costs and a price test on the products the model would move most
are worth more than another decimal place on ε.

## What changed in the rework

- Diagnosed the FE-vs-IV disagreement (variance decomposition, IV with fixed effects, specification grid).
- Added double ML (hand-written, cross-checked against `doubleml`) and an Anderson–Rubin interval.
- Caught and removed a bad control; clustered every interval by product (naive OLS and pooled IV were not).
- Replaced "price on the fixed-effects number" with a regret analysis across the credible range.
- Corrected the first-stage F the first version reported; noted the per-product uplift as optimistic.
- Added tests on synthetic panels with a known elasticity; notebooks 02/04/05 are built from `notebooks/build.py`.

## Data

Not committed. Fetch into `data/raw/`:
```bash
kaggle datasets download -d suddharshan/retail-price-optimization -p data/raw --unzip
```
[Retail Price Optimization (Suddharshan)](https://www.kaggle.com/datasets/suddharshan/retail-price-optimization),
CC0: 52 products × up to 20 months (Olist marketplace, Brazil), 676 rows.

**v2** (not started): dunnhumby *Breakfast at the Frat*, weekly store-level prices with real feature/display/TPR
promotion flags. Its download page asks for a sign-up and acceptance of dunnhumby's terms.

## Layout

```
src/
  data.py          load_prepared(): logs, month index, season, markdown proxy
  elasticity.py    naive_ols, iv_2sls, fixed_effects, fe_iv (+ Anderson-Rubin), dml_plr,
                   price_variance_decomposition, specification_grid, per_product_elasticities
  optimize.py      optimal_price, price_rule, regret_table, per_product_counterfactual
notebooks/         01_eda, 02_elasticity, 03_optimize, 04_validation, 05_decision
  build.py         generates 02, 04, 05 from source
kaggle/            self-contained notebook (statsmodels + scikit-learn only); build.py generates it
reports/figures/   specification_grid.png, regret_table.png
tests/             estimators recover a known ε on synthetic panels; pricing math
```

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                                   # 8 tests
python -m src.elasticity                    # variance decomposition + specification grid (~2 min)
python notebooks/build.py && jupyter nbconvert --to notebook --execute --inplace notebooks/0*.ipynb
```

### Publish on Kaggle
```bash
python kaggle/build.py && cd kaggle && kaggle kernels push   # williemaize/retail-pricing-optimization
```

## Assumptions and caveats

- Constant elasticity, one per product (or one overall); no cross-product cannibalization or competitor reaction.
- Unit cost is assumed as a share of price; the data has none.
- Double ML and fixed effects assume that, given product and month effects (and controls for double ML), the
  remaining price changes are as good as random. The instrument that could test this is too weak here.
- 52 products and at most 20 months: every interval is wide.

## References

- V. Chernozhukov, D. Chetverikov, M. Demirer, E. Duflo, C. Hansen, W. Newey, J. Robins. *Double/debiased
  machine learning for treatment and structural parameters.* The Econometrics Journal 21(1), 2018.
- P. Bach, V. Chernozhukov, M. S. Kurz, M. Spindler. *DoubleML: An Object-Oriented Implementation of Double
  Machine Learning in Python.* JMLR 23(53), 2022.
- T. W. Anderson, H. Rubin. *Estimation of the parameters of a single equation in a complete system of
  stochastic equations.* Annals of Mathematical Statistics 20(1), 1949.
- D. Staiger, J. H. Stock. *Instrumental variables regression with weak instruments.* Econometrica 65(3), 1997.
- J. D. Angrist, J.-S. Pischke. *Mastering 'Metrics.* Princeton, 2015: weak instruments (PDF p.162), bad
  controls (PDF p.233).
- M. Facure. *Causal Inference in Python.* O'Reilly, 2023: margin, not revenue (p.245); double ML (PDF p.270).
