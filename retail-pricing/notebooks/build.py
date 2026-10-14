"""Build notebooks 02, 04 and 05 from source so they stay in step with src/.

    python notebooks/build.py && jupyter nbconvert --to notebook --execute --inplace notebooks/0[245]_*.ipynb
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent
SETUP = '''import sys; sys.path.insert(0, "..")
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src.data import load_prepared
FIG = Path("../reports/figures"); FIG.mkdir(parents=True, exist_ok=True)
df = load_prepared()'''


def nb(cells):
    book = nbf.v4.new_notebook()
    book.cells = [nbf.v4.new_markdown_cell(c[3:]) if c.startswith("md:") else nbf.v4.new_code_cell(c) for c in cells]
    book.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return book


ELASTICITY = [
    """md:# 02 — Elasticity: why the first estimates disagreed, and what survives

The first version reported three numbers that did not agree: naive OLS **−0.13**, product+time fixed
effects **−2.69**, and 2SLS with competitor prices **−0.16**. A reviewer would ask which one to price on.
This notebook answers that by asking a different question first: **which price variation identifies each
estimate?**""",
    SETUP + "\nfrom src.elasticity import price_variance_decomposition, specification_grid, CONTROLS",
    """md:## 1. Almost all price variation is *between* products

A 30-dollar towel and a 300-dollar console differ in price for reasons that have nothing to do with demand
response. Only the month-to-month changes *within* a product say anything about elasticity.""",
    "price_variance_decomposition(df)",
    """md:97% of the variance of log price is between products and 3% within. Any estimator without product
effects is identified mostly by the 97%, the same variation that makes naive OLS look inelastic. The
first version's pooled IV had no product effects, so it agreed with naive OLS for the same reason, not
because competitor prices "found" an inelastic truth.""",
    """md:## 2. A bad control: `customers`

`customers` looks like category traffic, a natural demand shifter to control for. It is not usable: it is
the count of the category's buyers from the same sales the model predicts.""",
    '''g = df.groupby(["product_category_name", "period"]).agg(customers=("customers", "first"), qty_sum=("qty", "sum"))
print("corr(log customers, log category units):", round(np.corrcoef(np.log(g.customers), np.log(g.qty_sum))[0, 1], 3))
print("customers / category units, median:", round((g.customers / g.qty_sum).median(), 2), " max:", round((g.customers / g.qty_sum).max(), 2))''',
    """md:A correlation of 0.99 with the category's unit sales, and never larger than it, means controlling for
`customers` partly controls for the outcome, which pulls the elasticity toward zero (it moved fixed
effects from −2.4 to −1.2). It is excluded; month fixed effects absorb market-wide demand (platform growth,
November sales) instead.""",
    "md:## 3. Every estimator, grouped by the variation it uses",
    """grid = specification_grid(df)
grid.round(3)""",
    '''fig, ax = plt.subplots(figsize=(7, 3.6))
y = np.arange(len(grid))[::-1]
colors = ["tab:gray" if v.startswith("pooled") else "tab:blue" for v in grid.variation]
for yi, r, col in zip(y, grid.itertuples(), colors):
    ax.errorbar(r.epsilon, yi, xerr=[[r.epsilon - r.ci_low], [r.ci_high - r.epsilon]], fmt="o", color=col, capsize=3)
LABEL = {"naive_ols": "naive OLS", "iv_2sls": "IV, no product effects", "fixed_effects": "FE: product",
         "fixed_effects_tfe": "FE: product + month", "fe_iv": "IV + FE: product", "fe_iv_tfe": "IV + FE: product + month",
         "dml_plr": "double ML (within product)"}
ax.set_yticks(y, [LABEL[m] for m in grid.method])
ax.axvline(-1, ls="--", c="tab:red", lw=1); ax.text(-0.95, -0.6, "ε = −1", fontsize=8, color="tab:red")
ax.axvline(0, c="k", lw=0.5)
ax.set_xlabel("price elasticity of demand (95% CI, clustered by product)")
ax.set_title("Pooled (grey) vs within-product (blue) elasticity estimates", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "specification_grid.png", dpi=140); plt.show()''',
    """md:## Reading it

- **Pooled (grey):** naive OLS and pooled IV both sit near −0.15. Same variation, same bias.
- **Fixed effects and double ML agree demand is elastic:** −2.4 to −2.7 and −2.2, intervals overlapping
  and all below −1. Double ML (Chernozhukov et al., 2018) relies on the controls and product effects, not a
  model of the price-setting process, and matches the `doubleml` package (−2.19, CI −3.04 to −1.35).
- **IV with fixed effects is uninformative, not contradictory.** Once product effects take out the
  between-product variation, competitor prices barely predict own price: the cluster-robust first-stage F is
  about 5 (below 10 is weak). The usual 2SLS interval is then unreliable, and the weak-instrument-robust
  Anderson–Rubin interval runs from about −4 (−5.8 without month effects) to beyond +4: it neither confirms nor refutes the others.
  (An earlier draft read F ≈ 18 from linearmodels' diagnostics, a chi-square that ignores clustering.)

**Planning number:** ε ≈ −2.2 (double ML). Credible range from the two informative estimators' intervals:
about −1.35 to −3.6. Notebook 05 asks what that range does to the pricing decision.""",
]

VALIDATION = [
    """md:# 04 — Per-product counterfactual validation

Each product gets its **own** elasticity, partial-pooled toward the double-ML estimate (raw per-product
slopes from ~13 months are very noisy), its margin-maximizing price under guardrails (±25% of the reference
price; hold when ε ≥ −1), and a margin change against the price actually charged.""",
    SETUP + """
from src.elasticity import dml_plr, per_product_elasticities
from src.optimize import per_product_counterfactual
pool = dml_plr(df).epsilon
etab, _ = per_product_elasticities(df, pool_epsilon=pool)
print(f"pooled (double ML) epsilon = {pool:.2f}")
etab[["eps_raw", "eps"]].describe().round(2)""",
    "md:## Cost-sensitivity sweep (unit cost is not in the data)",
    """sweep = pd.DataFrame([per_product_counterfactual(df, etab, cost_frac=cf)[1] for cf in [0.4, 0.5, 0.6, 0.7]])
sweep.round(2)""",
    """pp, summary = per_product_counterfactual(df, etab, cost_frac=0.6)
print(summary)
pp.assign(action=np.select([pp.p_star < pp.p_ref * 0.995, pp.p_star > pp.p_ref * 1.005], ["cut", "raise"], "hold")).action.value_counts()""",
    """md:## Verdict

At a 60% cost share the per-product rule moves about two thirds of products (cuts and raises roughly
balanced) and the counterfactual margin rises about 17%. Read that as an **optimistic bound**: it is
in-sample, assumes constant elasticity and a cost share, and much of it comes from per-product elasticities
that, even after shrinkage, rest on about 13 months each. With one elasticity for all products (notebook 05)
the gain at the same cost is about +1% when the estimate is right.""",
]

DECISION = [
    """md:# 05 — Does the uncertainty change the decision?

Scenarios: the naive foil (−0.13), the two informative estimates (double ML −2.2, fixed effects −2.7), and
the edges of their 95% intervals (−1.35 and −3.6). The **regret table** sets prices with one elasticity and
scores them as if another were true. A pricing rule is safe if its row has no large negative cells.""",
    SETUP + """
from src.elasticity import naive_ols, fixed_effects, dml_plr
from src.optimize import regret_table
dml, fe = dml_plr(df), fixed_effects(df)
E = {"naive": naive_ols(df).epsilon, "low edge": dml.ci_high, "double ML": dml.epsilon,
     "fixed effects": fe.epsilon, "high edge": fe.ci_low}
{k: round(v, 2) for k, v in E.items()}""",
    """tables = {c: regret_table(df, E, cost_frac=c) for c in (0.4, 0.6, 0.7)}
credible = [k for k in E if k != "naive"]
for c, t in tables.items():
    print(f"unit cost = {c:.0%} of price: margin change vs status quo (%)")
    show = t.assign(**{"worst (credible)": t[credible].min(axis=1), "if right": np.diag(t.values)})
    print(show.round(1).to_string())
    robust = show.loc[credible, "worst (credible)"].idxmax()
    print(f"-> most robust rule: prices set with '{robust}' (worst case {show.loc[robust, 'worst (credible)']:+.1f}%)\\n")""",
    '''fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
for ax, (c, t) in zip(axes, tables.items()):
    im = ax.imshow(t.values, cmap="RdYlGn", vmin=-40, vmax=40)
    ax.set_xticks(range(len(t.columns)), t.columns, rotation=30, fontsize=8)
    ax.set_yticks(range(len(t.index)), t.index, fontsize=8)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            ax.text(j, i, f"{t.values[i, j]:+.0f}", ha="center", va="center", fontsize=8)
    ax.set_title(f"cost = {c:.0%} of price"); ax.set_xlabel("true elasticity")
axes[0].set_ylabel("prices set with")
fig.colorbar(im, ax=axes, shrink=0.8, label="margin change vs status quo (%)")
fig.savefig(FIG / "regret_table.png", dpi=140, bbox_inches="tight"); plt.show()''',
    """md:## Reading it

"worst (credible)" is the row's minimum over the four credible scenarios (the naive foil is excluded as a
possible truth); "if right" is the diagonal, what the rule earns when its own estimate is correct.

- **The naive estimate never moves a price** (ε > −1 means "hold"): it never loses, and never gains.
- **At a 40% cost share** every elastic estimate cuts prices to the −25% guardrail, so they tie: +10% to
  +65% if demand is as elastic as estimated, −14% if it sits at the low edge (−1.35).
- **At 60% and 70%, pricing on fixed effects (ε ≈ −2.7) is the most robust rule** (worst case about −5% and
  −7%). Pricing on double ML risks −11% to −18% if demand is at the high edge, because it then raises prices.
- **When a point estimate is right, the gain at a 60% cost share is small** (+1.3% for double ML, +0.4%
  for fixed effects): at central assumptions, current prices are already close to optimal. The +17% from notebook 04 comes mostly from
  per-product elasticities, which are noisy; treat it as an optimistic bound.
- **Unit cost drives the answer as much as the elasticity does.** The same estimate says "cut to the
  guardrail" at a 40% cost share and "hold or raise" at 70%. Real costs, then a price test on the products
  the model would move most, are worth more than another decimal place on ε.""",
]

if __name__ == "__main__":
    for name, cells in [("02_elasticity", ELASTICITY), ("04_validation", VALIDATION), ("05_decision", DECISION)]:
        nbf.write(nb(cells), HERE / f"{name}.ipynb")
        print("wrote", name)
