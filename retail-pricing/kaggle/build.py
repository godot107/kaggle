"""Rework the self-contained Kaggle notebook in place: new estimation and decision sections.

Runs on the stock Kaggle image: statsmodels, scikit-learn, numpy, pandas, matplotlib only
(no linearmodels / doubleml). `src/` is the reference implementation; executing the notebook locally
and comparing its table with `python -m src.elasticity` is the check.

    python kaggle/build.py            # rewrite the notebook
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
NB = HERE / "retail-pricing-optimization.ipynb"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


SETUP = r"""
import os, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
import statsmodels.api as sm  # statsmodels + sklearn only -> runs on the stock Kaggle image

sns.set_theme(style='whitegrid')
pd.set_option('display.max_columns', 50)

# auto-detect the CSV: glob anywhere under the Kaggle mount (folder name
# varies), then fall back to local checkouts.
CANDIDATES = (glob.glob('/kaggle/input/**/retail_price.csv', recursive=True)
              + ['../data/raw/retail_price.csv', 'data/raw/retail_price.csv'])
DATA = next((p for p in CANDIDATES if os.path.exists(p)), None)
if DATA is None:
    raise FileNotFoundError(
        'retail_price.csv not found. On Kaggle: Add Input -> search '
        '"Retail Price Optimization" (suddharshan). Available inputs: '
        + str(glob.glob('/kaggle/input/*')))
print('reading', DATA)
"""

PREP_MD = r"""
## Load & prepare
Add logs (constant-elasticity demand `q = A·p^ε` is linear in logs), an integer
month index for time effects, and a markdown proxy (this data has no explicit
promo flag, so we mark months where a product is priced below its own median).
"""

EDA_MD = r"""
## EDA: the pooled log–log cloud
Pooled across products the slope looks almost flat — the endogeneity problem
showing itself. The real signal is *within* a product over time.
"""

EDA = r"""
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
sns.scatterplot(data=df, x='log_p', y='log_q', hue='is_markdown', alpha=0.4, ax=ax[0])
ax[0].set(title='Pooled: log demand vs log price', xlabel='log(unit_price)', ylabel='log(qty)')

top = df['product_id'].value_counts().head(8).index
sns.scatterplot(data=df[df.product_id.isin(top)], x='log_p', y='log_q',
                hue='product_id', alpha=0.7, ax=ax[1], legend=False)
ax[1].set(title='Within-product (8 products): slopes steepen', xlabel='log(unit_price)', ylabel='')
plt.tight_layout(); plt.show()
"""

OPT_MD = r"""
## 4. From elasticity to the margin-maximizing price
For `q = A·p^ε` (ε < −1), margin `(p−c)·q(p)` is maximized at `p* = c·ε/(ε+1)`.
Using the double-ML elasticity, we anchor the curve to a representative point and sweep assumed
unit cost (the data has no cost field).
"""

PERPRODUCT_MD = r"""
### 4b. Per-product counterfactual
Does acting on the model beat the prices actually charged? Estimate **each product's own**
elasticity, set its margin-maximizing price, and aggregate the margin uplift vs status quo.

Two honest problems, two standard fixes:
1. Per-product slopes are **noisy** (~13 months each) -> partial-pool (empirical-Bayes
   shrinkage) toward the pooled elasticity.
2. Constant-elasticity **extrapolates** -> cap extreme ε and clip price moves to a ±25%
   guardrail (keeps recommendations near the observed price support, like real pricing teams).
"""

PERPRODUCT = r"""
def per_product_elasticities(df, eps_pool, min_obs=4, min_levels=3):
    recs = []
    for pid, g in df.groupby('product_id'):
        if len(g) < min_obs or g['log_p'].nunique() < min_levels:
            recs.append((pid, len(g), np.nan, np.nan)); continue
        m = smf.ols('log_q ~ log_p', data=g).fit()
        recs.append((pid, len(g), m.params['log_p'], m.bse['log_p']))
    e = pd.DataFrame(recs, columns=['product_id', 'n', 'eps_raw', 'se'])
    est = e['eps_raw'].notna()
    # empirical-Bayes shrinkage toward the pooled elasticity (precision-weighted)
    tau2 = max(0.0, e.loc[est, 'eps_raw'].var(ddof=1) - (e.loc[est, 'se'] ** 2).mean())
    e['w'] = tau2 / (tau2 + e['se'] ** 2)
    e['eps'] = np.where(est, e['w'] * e['eps_raw'] + (1 - e['w']) * eps_pool, eps_pool)
    return e

def per_product_counterfactual(df, etab, cost_frac=0.6, eps_floor=-6.0, max_move=0.25):
    ref = df.groupby('product_id').agg(p_ref=('unit_price', 'median'),
                                       q_ref=('qty', 'median'), n=('qty', 'size')).reset_index()
    m = ref.merge(etab[['product_id', 'eps']], on='product_id', how='left')
    rows = []
    for r in m.itertuples():
        eps = max(r.eps, eps_floor)              # cap noisy extreme elasticities
        c = cost_frac * r.p_ref
        if eps < -1:
            p_unc = c * eps / (eps + 1)
            lo, hi = r.p_ref * (1 - max_move), r.p_ref * (1 + max_move)
            p_star = min(max(p_unc, lo), hi)     # guardrail: stay near observed support
        else:
            p_star = r.p_ref                     # not elastic -> hold price
        A = r.q_ref / r.p_ref ** eps
        m_obs = (r.p_ref - c) * r.q_ref
        m_star = (p_star - c) * A * p_star ** eps
        rows.append({'product_id': r.product_id, 'n': r.n, 'eps': eps, 'p_ref': r.p_ref,
                     'p_star': p_star, 'price_change_%': 100 * (p_star - r.p_ref) / r.p_ref,
                     'margin_obs': m_obs, 'margin_star': m_star,
                     'uplift_%': 100 * (m_star - m_obs) / m_obs})
    pp = pd.DataFrame(rows); w = pp['n']
    summary = {'cost_frac': cost_frac, 'n_optimizable': int((pp.eps < -1).sum()),
               'share_price_up': round(float((pp.p_star > pp.p_ref).mean()), 2),
               'weighted_uplift_%': round(float(100 * (w * (pp.margin_star - pp.margin_obs)).sum()
                                                  / (w * pp.margin_obs).sum()), 1),
               'median_uplift_%': round(float(pp['uplift_%'].median()), 1)}
    return pp, summary

etab = per_product_elasticities(df, eps_pool=eps)  # eps = pooled double-ML estimate from above
sweep = pd.DataFrame([per_product_counterfactual(df, etab, cost_frac=cf)[1]
                      for cf in [0.4, 0.5, 0.6, 0.7]])
sweep
"""

PERPRODUCT_RUN = r"""
pp, summary = per_product_counterfactual(df, etab, cost_frac=0.6)
print(summary)
print('price move -> cut:', int((pp['price_change_%'] < -0.01).sum()),
      '| hold:', int((pp['price_change_%'].abs() <= 0.01).sum()),
      '| raise:', int((pp['price_change_%'] > 0.01).sum()))
pp.sort_values('uplift_%', ascending=False).round(2).head(8)
"""


INTRO = """
# Retail Pricing Optimization: what's the *real* price elasticity, and does it change the price?

**Thesis:** a naive `quantity ~ price` regression makes retail demand look nearly *inelastic*. Stores price
expensive and cheap products differently for reasons unrelated to demand response, and that between-product
variation swamps the signal. Using only each product's own price changes over time, fixed effects and double
ML agree demand is **elastic** (ε ≈ −2.2 to −2.7); an instrument-based check turns out to be too weak to
say either way. The last section asks whether the remaining uncertainty changes the pricing decision.

1. Where the price variation is (97% between products, 3% within).
2. A bad control to avoid (`customers` is built from the outcome).
3. Seven estimators, grouped by the variation they use: naive, pooled IV, fixed effects, IV with fixed
   effects, double ML.
4. Margin-maximizing prices, per product, with guardrails.
5. A regret table: what pricing on each estimate earns or costs if another one is true.

Data: [Retail Price Optimization (Suddharshan)](https://www.kaggle.com/datasets/suddharshan/retail-price-optimization),
a product x month panel (52 products, 9 categories, up to 20 months).
"""

PREP = """
COMP = ['comp_1', 'comp_2', 'comp_3']  # competitor prices -> instruments

def load_prepared(path=DATA):
    df = pd.read_csv(path).copy()
    df['period'] = (df['year'] * 12 + df['month']).astype(int)  # int month index
    df['log_q'] = np.log(df['qty'])
    df['log_p'] = np.log(df['unit_price'])
    for c in COMP:
        df[f'log_{c}'] = np.log(df[c])
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    med = df.groupby('product_id')['unit_price'].transform('median')
    df['is_markdown'] = df['unit_price'] < med
    return df

df = load_prepared()
print(df.shape, '| products:', df.product_id.nunique(), '| months:', df.period.nunique())
df[['product_id', 'period', 'unit_price', 'qty', 'log_p', 'log_q', 'is_markdown']].head()
"""

VARIANCE_MD = """
## 1. Where is the price variation?
Only a product's own price changes over time say anything about how *its* demand responds. Price
differences *between* products (a towel vs a console) mostly reflect what the product is.
"""

VARIANCE = """
within = df['log_p'] - df.groupby('product_id')['log_p'].transform('mean')
print(f"share of log-price variance WITHIN products: {within.var() / df['log_p'].var():.1%}")
"""

BADCTRL_MD = """
97% of the variation is between products, which is what any estimator *without* product effects leans on.

## 2. A bad control: `customers`
`customers` looks like category traffic, a natural demand control. It is the category's buyer count from
the same transactions we model, so controlling for it partly controls for the outcome.
"""

BADCTRL = """
g = df.groupby(['product_category_name', 'period']).agg(customers=('customers', 'first'), units=('qty', 'sum'))
print('corr(log customers, log category units):', round(np.corrcoef(np.log(g.customers), np.log(g.units))[0, 1], 3))
print('customers / category units: median', round((g.customers / g.units).median(), 2), '| max', round((g.customers / g.units).max(), 2))
"""

EST_MD = """
Correlation 0.99, never above 1: excluded. Month fixed effects absorb market-wide demand swings instead.

## 3. Elasticity, seven ways, grouped by the variation they use
- **naive OLS** and **pooled IV** (competitor prices, no product effects) use between + within variation.
- **fixed effects** compare each product with itself (optionally also net of each month's shock).
- **IV + fixed effects**: competitor prices instrument the *within-product* price changes.
- **double ML** (partially linear, Chernozhukov et al. 2018): within-product, with random-forest nuisance
  models cross-fitted in folds grouped by product.

All intervals are clustered by product.
"""

EST = r"""
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

CONTROLS = ['holiday', 'weekday', 'weekend', 'freight_price', 'ps1', 'ps2', 'ps3',
            'fp1', 'fp2', 'fp3', 'month_sin', 'month_cos', 'period']
SEASON = {'holiday', 'weekday', 'weekend', 'month_sin', 'month_cos', 'period'}
groups = df['product_id']

def ci(b, se):
    return b - 1.96 * se, b + 1.96 * se

def naive_ols(df):
    m = smf.ols('log_q ~ log_p', data=df).fit(cov_type='cluster', cov_kwds={'groups': groups})
    return ('naive OLS', 'pooled', m.params['log_p'], *ci(m.params['log_p'], m.bse['log_p']), '')

def fixed_effects(df, month=True):
    f = 'log_q ~ log_p + C(product_id)' + (' + C(period)' if month else '')
    m = smf.ols(f, data=df).fit(cov_type='cluster', cov_kwds={'groups': groups})
    return ('FE: product' + (' + month' if month else ''), 'within', m.params['log_p'],
            *ci(m.params['log_p'], m.bse['log_p']), '')

def tsls(df, exog, product_fe, month_fe):
    # 2SLS by hand: build the design, instrument log_p with competitor prices, cluster by product
    rhs = ' + '.join(['1'] + (['C(product_id)'] if product_fe else []) + (['C(period)'] if month_fe else []) + exog)
    W = smf.ols('log_q ~ ' + rhs, data=df).exog                  # exogenous design incl. dummies
    Z = np.column_stack([W, df[[f'log_{c}' for c in COMP]].to_numpy()])
    d, y = df['log_p'].to_numpy(), df['log_q'].to_numpy()
    first = sm.OLS(d, Z).fit(cov_type='cluster', cov_kwds={'groups': groups})
    k = W.shape[1]
    R = np.zeros((len(COMP), Z.shape[1])); R[np.arange(len(COMP)), k + np.arange(len(COMP))] = 1
    F = float(first.f_test(R).fvalue)                            # cluster-robust partial F
    X = np.column_stack([W, d]); Xh = np.column_stack([W, first.fittedvalues])
    beta = np.linalg.lstsq(Xh, y, rcond=None)[0]
    u = y - X @ beta                                              # residuals with the ACTUAL price
    bread = np.linalg.pinv(Xh.T @ Xh)
    meat = sum(np.outer(s, s) for s in (pd.DataFrame(Xh * u[:, None]).groupby(groups.to_numpy()).sum().to_numpy()))
    G, n = groups.nunique(), len(y)
    V = bread @ meat @ bread * G / (G - 1) * (n - 1) / (n - X.shape[1])
    return beta[-1], np.sqrt(V[-1, -1]), F

def pooled_iv(df):
    b, se, F = tsls(df, [], product_fe=False, month_fe=False)
    return ('IV, no product effects', 'pooled', b, *ci(b, se), f'F={F:.0f}')

def fe_iv(df, month=True):
    exog = [c for c in CONTROLS if not (month and c in SEASON)]
    b, se, F = tsls(df, exog, product_fe=True, month_fe=month)
    return ('IV + FE: product' + (' + month' if month else ''), 'within', b, *ci(b, se),
            f'partial F={F:.1f}' + (' (weak)' if F < 10 else ''))

def dml_plr(df, n_folds=5, n_rep=10, seed=0):
    cols = ['log_q', 'log_p', *CONTROLS]
    w = df[cols] - df.groupby('product_id')[cols].transform('mean')   # within-product
    y, d, X = w['log_q'].to_numpy(), w['log_p'].to_numpy(), w[CONTROLS].to_numpy()
    g = groups.to_numpy(); thetas, ses = [], []
    for r in range(n_rep):
        perm = {p: i for i, p in enumerate(np.random.default_rng(seed + r).permutation(np.unique(g)))}
        uy, ud = np.empty_like(y), np.empty_like(d)
        for tr, te in GroupKFold(n_folds).split(X, groups=[perm[p] for p in g]):
            rf = lambda: RandomForestRegressor(300, min_samples_leaf=5, max_features=0.5, random_state=seed, n_jobs=-1)
            uy[te] = y[te] - rf().fit(X[tr], y[tr]).predict(X[te])
            ud[te] = d[te] - rf().fit(X[tr], d[tr]).predict(X[te])
        th = ud @ uy / (ud @ ud)
        psi = pd.Series(ud * (uy - th * ud)).groupby(g).sum().to_numpy()
        thetas.append(th); ses.append(np.sqrt((psi ** 2).sum()) / (ud @ ud))
    th = float(np.median(thetas))
    se = float(np.median(np.sqrt(np.square(ses) + np.square(np.array(thetas) - th))))
    return ('double ML (within product)', 'within', th, *ci(th, se), f'{n_folds}-fold grouped x{n_rep}')

rows = [naive_ols(df), pooled_iv(df), fixed_effects(df, month=False), fixed_effects(df),
        fe_iv(df, month=False), fe_iv(df), dml_plr(df)]
res = pd.DataFrame(rows, columns=['method', 'variation', 'epsilon', 'ci_low', 'ci_high', 'note'])
res.round(3)
"""

PLOT = """
fig, ax = plt.subplots(figsize=(8, 3.8))
y = np.arange(len(res))[::-1]
for yi, r in zip(y, res.itertuples()):
    ax.errorbar(r.epsilon, yi, xerr=[[r.epsilon - r.ci_low], [r.ci_high - r.epsilon]], fmt='o', capsize=3,
                color='tab:gray' if r.variation == 'pooled' else 'tab:blue')
ax.axvline(-1, ls='--', color='tab:red', lw=1); ax.axvline(0, color='k', lw=0.5)
ax.set_yticks(y); ax.set_yticklabels(res['method'])
ax.set(xlabel='elasticity ε (95% CI, clustered by product)',
       title='Pooled (grey) vs within-product (blue) estimates')
plt.tight_layout(); plt.show()
"""

READ_MD = """
### Reading the result
- **Pooled estimates agree with each other and are wrong for the same reason.** Naive OLS (≈ −0.13) and IV
  without product effects (≈ −0.16) lean on between-product variation. The first version of this notebook
  read the IV as a rival causal estimate; it is the same bias.
- **Fixed effects and double ML agree demand is elastic:** −2.4 to −2.7 and ≈ −2.2, intervals overlapping and
  all below −1.
- **IV with fixed effects is uninformative, not contradictory.** Within a product, competitor prices barely
  predict own price (cluster-robust first-stage F ≈ 5; below 10 is weak), so the 2SLS interval is unreliable.
  A weak-instrument-robust Anderson–Rubin interval (computed in the repo) runs from about −4 (−5.8 without month effects) to beyond +4.
- **Planning number: double ML ≈ −2.2**; credible range from the informative intervals about −1.35 to −3.6.

Lagged own price is not used as an instrument: it predicts price almost perfectly (sticky prices) but carries
last month's demand shock, which breaks the exclusion restriction.
"""

OPT = """
def optimal_price(c, eps):
    if eps >= -1:
        raise ValueError(f'eps={eps:.3f} not elastic (need < -1): no interior optimum')
    return c * eps / (eps + 1)

eps = res.loc[res.method == 'double ML (within product)', 'epsilon'].iloc[0]
p_obs, q_obs = df['unit_price'].median(), df['qty'].median()
A = q_obs / p_obs ** eps  # intercept through the observed point
margin = lambda p, c: (p - c) * A * p ** eps

scen = []
for frac in [0.4, 0.5, 0.6, 0.7]:
    c = frac * p_obs
    p_star = optimal_price(c, eps)
    uplift = 100 * (margin(p_star, c) - margin(p_obs, c)) / margin(p_obs, c)
    scen.append({'cost_frac': frac, 'cost': round(c, 2), 'p_obs': round(p_obs, 2),
                 'p_star': round(p_star, 2), 'margin_uplift_%': round(uplift, 1)})
pd.DataFrame(scen)
"""

REGRET_MD = """
## 5. Does the uncertainty change the decision? The regret table
Scenarios: the naive foil, double ML, fixed effects, and the edges of their 95% intervals ("low edge" ≈ −1.35,
"high edge" ≈ −3.6). Prices are **set** with one elasticity (rows) and demand **follows** another (columns). The rule is the one a
team would ship: closed-form price, clipped to ±25% of the current price, hold if ε ≥ −1. Cells are the
margin change vs the status quo. A safe rule has no large negative cells in its row.
"""

REGRET = """
def price_rule(p_ref, c, eps, max_move=0.25):
    return p_ref if eps >= -1 else float(np.clip(c * eps / (eps + 1), p_ref * (1 - max_move), p_ref * (1 + max_move)))

def regret_table(df, E, cost_frac):
    ref = df.groupby('product_id').agg(p=('unit_price', 'median'), q=('qty', 'median'), n=('qty', 'size'))
    out = {}
    for s_name, e_set in E.items():
        row = {}
        for t_name, e_true in E.items():
            obs = new = 0.0
            for r in ref.itertuples():
                c = cost_frac * r.p; p = price_rule(r.p, c, e_set); A = r.q / r.p ** e_true
                obs += r.n * (r.p - c) * r.q; new += r.n * (p - c) * A * p ** e_true
            row[t_name] = 100 * (new - obs) / obs
        out[s_name] = row
    return pd.DataFrame(out).T

row = lambda m: res.loc[res.method == m].iloc[0]
dml, fe = row('double ML (within product)'), row('FE: product + month')
E = {'naive': row('naive OLS').epsilon, 'low edge': dml.ci_high, 'double ML': dml.epsilon,
     'fixed effects': fe.epsilon, 'high edge': fe.ci_low}
credible = [k for k in E if k != 'naive']
for c in (0.4, 0.6, 0.7):
    t = regret_table(df, E, c)
    t['worst (credible)'] = t[credible].min(axis=1)
    print(f'unit cost = {c:.0%} of price (rows: prices set with; columns: true elasticity), margin change %')
    print(t.round(1).to_string())
    print('-> most robust:', t.loc[credible, 'worst (credible)'].idxmax(), '\\n')
"""

VERDICT_MD = """
### The punchline
- **The naive estimate never moves a price** (ε > −1 says "hold"): no losses, and every opportunity missed.
- **At a 40% cost share** every elastic estimate cuts to the −25% guardrail: +10% to +65% if demand is that
  elastic, −14% if it sits at the low edge.
- **At 60% and 70%, pricing on fixed effects is the most robust rule** (worst case ≈ −5% and −7%); pricing on
  double ML risks −11% to −18% if demand is at the high edge.
- **When a point estimate is right, the gain at a 60% cost share is about +1%**: current prices are already
  close to optimal there. The larger per-product uplift above leans on noisy per-product slopes; treat it as
  an optimistic bound.
- **Unit cost matters as much as ε.** Real costs, then a price test on the products the model would move
  most, are worth more than another decimal on the elasticity.

**Caveats:** constant elasticity is a functional-form assumption; costs are assumed; 52 products and ≤ 20
months leave wide intervals; static single-product pricing ignores competitor reaction and cannibalization.
**Next:** dunnhumby *Breakfast at the Frat* (weekly store-level prices with real promotion flags).
"""


def build():
    nb = json.loads(NB.read_text())                     # keeps the kernel metadata; cells are rebuilt
    nb["cells"] = [md(INTRO), code(SETUP), md(PREP_MD), code(PREP), md(EDA_MD), code(EDA),
                   md(VARIANCE_MD), code(VARIANCE), md(BADCTRL_MD), code(BADCTRL), md(EST_MD), code(EST),
                   code(PLOT), md(READ_MD), md(OPT_MD), code(OPT), md(PERPRODUCT_MD), code(PERPRODUCT),
                   code(PERPRODUCT_RUN), md(REGRET_MD), code(REGRET), md(VERDICT_MD)]
    import nbformat
    nb = nbformat.validator.normalize(nbformat.from_dict(nb))[1]
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{i:02d}"                        # stable ids: rebuilds don't churn the diff
    NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {NB.name}: {len(nb['cells'])} cells")


if __name__ == "__main__":
    build()
