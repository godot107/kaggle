"""Estimate price elasticity of demand three ways, from biased to causal.

All three regress log(qty) on log(price). They differ in how they handle
*price endogeneity* -- the fact that retailers set prices in response to demand,
which biases a naive slope toward zero (too inelastic).

    naive_ols        plain OLS log-log. The biased foil.
    fixed_effects    product (and optional time) fixed effects -- removes
                     time-invariant per-product confounding.
    iv_2sls          pooled 2SLS, competitor prices as instruments. Kept as the
                     *mis-specified* comparison: with no product effects it is
                     identified mostly by price differences BETWEEN products.
    fe_iv            2SLS with product (and optional month) effects: competitor
                     prices instrument the within-product price changes.
    dml_plr          double machine learning, partially linear model, on
                     within-product variation with flexible controls.

Why the first version disagreed (FE -2.7 vs IV -0.16): 97% of the variance of
log price is BETWEEN products (a 30-dollar item vs a 300-dollar item). FE uses only
the 3% within. Pooled IV, lacking product effects, leans on the between part,
the same variation that biases naive OLS. Put both on the same footing
(`fe_iv`) and the IV moves to the elastic side too, but with product effects the
competitor-price instruments are weak (clustered first-stage F about 5), so its
Anderson-Rubin interval is the one to read. `price_variance_decomposition` and `specification_grid`
make that visible.

Each returns an `ElasticityResult` with the point estimate and a 95% CI so the
naive-vs-corrected gap can be read off directly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from linearmodels.iv import IV2SLS
from linearmodels.panel import PanelOLS

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

from .data import COMP_PRICE_COLS

# Observed demand and cost shifters used as controls. Excluded on purpose:
#   customers     a "bad control": it is the category's buyer count from the same
#                 transactions (corr 0.99 with the category's unit sales, never above
#                 it), so controlling for it partly controls for the outcome and pulls
#                 the elasticity toward zero. Month effects absorb market-wide demand
#                 (platform growth, November sales) without that problem.
#   s, total_price  built from the outcome.
#   lag_price     carries last month's demand shock (see iv_2sls).
CONTROLS = ["holiday", "weekday", "weekend", "freight_price",
            "ps1", "ps2", "ps3", "fp1", "fp2", "fp3", "month_sin", "month_cos", "period"]


@dataclass
class ElasticityResult:
    method: str
    epsilon: float          # elasticity (slope on log price; expect < 0)
    ci_low: float
    ci_high: float
    n: int
    note: str = ""

    def __str__(self) -> str:
        return (
            f"{self.method:<14} epsilon = {self.epsilon:+.3f}  "
            f"95% CI [{self.ci_low:+.3f}, {self.ci_high:+.3f}]  (n={self.n})"
            + (f"  | {self.note}" if self.note else "")
        )


def naive_ols(df: pd.DataFrame) -> ElasticityResult:
    """Plain OLS: log_q ~ log_p, clustered by product. Biased toward zero by price endogeneity."""
    m = smf.ols("log_q ~ log_p", data=df).fit(cov_type="cluster", cov_kwds={"groups": df["product_id"]})
    ci = m.conf_int().loc["log_p"]
    return ElasticityResult(
        "naive_ols", m.params["log_p"], ci[0], ci[1], int(m.nobs),
        note="biased foil",
    )


def fixed_effects(df: pd.DataFrame, time_effects: bool = True) -> ElasticityResult:
    """Product fixed effects (optionally + time effects), clustered by product.

    Removes time-invariant per-product confounders (brand, category, quality).
    """
    panel = df.set_index(["product_id", "period"])
    mod = PanelOLS.from_formula(
        "log_q ~ log_p + EntityEffects" + (" + TimeEffects" if time_effects else ""),
        data=panel,
        drop_absorbed=True,
    )
    res = mod.fit(cov_type="clustered", cluster_entity=True)
    ci = res.conf_int().loc["log_p"]
    return ElasticityResult(
        "fixed_effects" + ("_tfe" if time_effects else ""), res.params["log_p"], ci["lower"], ci["upper"],
        int(res.nobs),
        note="product" + ("+time" if time_effects else "") + " FE, clustered",
    )


def iv_2sls(
    df: pd.DataFrame,
    instruments: list[str] | None = None,
) -> ElasticityResult:
    """Instrument log price with competitor prices (2SLS).

    Identifying assumption: instruments shift the firm's *cost/competition*
    (and hence its price) but don't directly move this product's demand shock.

    We default to **competitor prices only** and deliberately exclude lagged own
    price. Empirically lag_price predicts current price almost perfectly (sticky
    prices, first-stage R^2 ~ 0.99) -- a very *strong* instrument that is also
    *invalid*: lagged price carries lagged demand shocks, violating exclusion.
    Strength is necessary but not sufficient (Angrist & Pischke, *Mastering
    'Metrics*, ch. 3); validity is the binding constraint here.

    The reported note carries the cluster-robust first-stage F so weak-instrument
    problems are visible (rule of thumb: F < 10 is weak).
    """
    if instruments is None:
        instruments = [f"log_{c}" for c in COMP_PRICE_COLS]

    data = df.dropna(subset=["log_q", "log_p", *instruments])
    formula = "log_q ~ 1 + [log_p ~ " + " + ".join(instruments) + "]"
    res = IV2SLS.from_formula(formula, data=data).fit(cov_type="clustered", clusters=_cluster_codes(data))
    ci = res.conf_int().loc["log_p"]
    first_stage_f = cluster_wald_f(data, "log_p", ["1"], instruments)
    return ElasticityResult(
        "iv_2sls", res.params["log_p"], ci["lower"], ci["upper"], int(res.nobs),
        note=f"IV {', '.join(instruments)}; clustered first-stage F={first_stage_f:.0f}",
    )


def _cluster_codes(df):
    return df["product_id"].astype("category").cat.codes


def _fe_iv_rhs(time_effects: bool, controls: bool, instruments: list[str]) -> list[str]:
    exog = ["1", "C(product_id)"]
    if time_effects:
        exog.append("C(period)")
    if controls:
        exog += [c for c in CONTROLS if c not in instruments and not (time_effects and c in
                 {"period", "month_sin", "month_cos", "holiday", "weekday", "weekend"})]
    return exog


def cluster_wald_f(df: pd.DataFrame, lhs: str, exog: list[str], instruments: list[str]) -> float:
    """Cluster-robust (by product) Wald F that the instruments' coefficients are all zero.

    Used for the first stage (lhs = log_p: instrument strength) and for the Anderson-Rubin test.
    linearmodels' `first_stage.diagnostics['f.stat']` is a chi2(q) statistic that ignores the
    clustering; on this panel it reads 18 where the clustered F is about 5.
    """
    m = smf.ols(f"{lhs} ~ {' + '.join(exog + instruments)}", data=df).fit(
        cov_type="cluster", cov_kwds={"groups": df["product_id"]})
    return float(m.f_test(", ".join(f"{z} = 0" for z in instruments)).fvalue)


def anderson_rubin_ci(df: pd.DataFrame, exog: list[str], instruments: list[str],
                      grid=np.linspace(-8, 4, 241), alpha: float = 0.05) -> tuple[float, float]:
    """Weak-instrument-robust confidence set (Anderson & Rubin, 1949): every theta for which the
    instruments do not explain log_q - theta * log_p. Returns its hull on the grid; an end at the
    grid edge means the set is unbounded in that direction."""
    from scipy.stats import f as fdist
    crit = fdist.ppf(1 - alpha, len(instruments), df["product_id"].nunique() - 1)
    keep = []
    for th in grid:
        d = df.assign(_ar=df["log_q"] - th * df["log_p"])
        if cluster_wald_f(d, "_ar", exog, instruments) < crit:
            keep.append(th)
    return (float(min(keep)), float(max(keep))) if keep else (np.nan, np.nan)


def fe_iv(df: pd.DataFrame, time_effects: bool = True, controls: bool = True,
          instruments: list[str] | None = None, ar: bool = False) -> ElasticityResult:
    """2SLS with product (optionally month) fixed effects, clustered by product.

    Competitor prices instrument the within-product movement of own price. Month effects
    (default) take out market-wide demand swings that would otherwise move competitor prices and
    this product's demand together. The note carries the cluster-robust first-stage F; here it is
    about 5, a WEAK instrument, so the 2SLS interval is not reliable. `ar=True` adds the
    Anderson-Rubin interval, which is.
    """
    if instruments is None:
        instruments = [f"log_{c}" for c in COMP_PRICE_COLS]
    exog = _fe_iv_rhs(time_effects, controls, instruments)
    formula = f"log_q ~ {' + '.join(exog)} + [log_p ~ {' + '.join(instruments)}]"
    res = IV2SLS.from_formula(formula, data=df).fit(cov_type="clustered", clusters=_cluster_codes(df))
    ci = res.conf_int().loc["log_p"]
    f = cluster_wald_f(df, "log_p", exog, instruments)
    note = (f"product{'+month' if time_effects else ''} FE{' + controls' if controls else ''}; "
            f"clustered first-stage F={f:.1f}{' (weak)' if f < 10 else ''}")
    if ar:
        lo, hi = anderson_rubin_ci(df, exog, instruments)
        note += f"; Anderson-Rubin 95% [{lo:+.2f}, {hi:+.2f}]"
    return ElasticityResult("fe_iv" + ("_tfe" if time_effects else ""), res.params["log_p"],
                            ci["lower"], ci["upper"], int(res.nobs), note=note)


def _within(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Subtract each product's mean: the fixed-effects transform."""
    return df[cols] - df.groupby("product_id")[cols].transform("mean")


def dml_plr(df: pd.DataFrame, n_folds: int = 5, n_rep: int = 10, seed: int = 0,
            learner=None) -> ElasticityResult:
    """Double ML, partially linear model, on within-product variation.

        y~ = theta * d~ + g(X~) + e,     d~ = m(X~) + v

    y~, d~, X~ are log quantity, log price and the controls with each product's
    mean removed (fixed effects). g and m are random forests, cross-fitted with
    folds grouped by product so no product is in its own nuisance model's
    training data. theta is the slope of the outcome residual on the price
    residual (Chernozhukov et al., 2018). Repeated over n_rep fold splits; the
    median estimate and a product-clustered standard error are reported.

    Identifying assumption: given the controls and the product effect, the
    remaining month-to-month price changes are as good as random. Stronger than
    IV's, but uses no instrument; agreement between the two is the evidence.
    """
    if learner is None:
        learner = lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=5,  # noqa: E731
                                                max_features=0.5, random_state=seed, n_jobs=-1)
    w = _within(df, ["log_q", "log_p", *CONTROLS])
    y, d, X = w["log_q"].to_numpy(), w["log_p"].to_numpy(), w[CONTROLS].to_numpy()
    groups = df["product_id"].to_numpy()
    thetas, ses = [], []
    for r in range(n_rep):
        rng = np.random.default_rng(seed + r)
        perm = {g: i for i, g in enumerate(rng.permutation(np.unique(groups)))}
        folds = GroupKFold(n_splits=n_folds).split(X, groups=[perm[g] for g in groups])
        uy, ud = np.empty_like(y), np.empty_like(d)
        for tr, te in folds:
            uy[te] = y[te] - learner().fit(X[tr], y[tr]).predict(X[te])
            ud[te] = d[te] - learner().fit(X[tr], d[tr]).predict(X[te])
        theta = (ud @ uy) / (ud @ ud)
        psi = ud * (uy - theta * ud)                       # score per row
        by_product = pd.Series(psi).groupby(groups).sum().to_numpy()
        se = np.sqrt((by_product ** 2).sum()) / (ud @ ud)  # clustered by product
        thetas.append(theta)
        ses.append(se)
    theta = float(np.median(thetas))
    se = float(np.median(np.sqrt(np.square(ses) + np.square(np.array(thetas) - theta))))  # DoubleML's median aggregation
    return ElasticityResult(
        "dml_plr", theta, theta - 1.96 * se, theta + 1.96 * se, len(y),
        note=f"within-product, RF nuisances, {n_folds}-fold grouped cross-fit x{n_rep}",
    )


def price_variance_decomposition(df: pd.DataFrame) -> dict:
    """Share of log-price variance between products vs within a product over time."""
    total = df["log_p"].var()
    within = _within(df, ["log_p"])["log_p"].var()
    return {"between": float(1 - within / total), "within": float(within / total)}


def specification_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Every estimator, grouped by which price variation identifies it."""
    rows = [
        ("pooled (between + within)", naive_ols(df)),
        ("pooled (between + within)", iv_2sls(df)),
        ("within product", fixed_effects(df, time_effects=False)),
        ("within product", fixed_effects(df, time_effects=True)),
        ("within product", fe_iv(df, time_effects=False, ar=True)),
        ("within product", fe_iv(df, time_effects=True, ar=True)),
        ("within product", dml_plr(df)),
    ]
    return pd.DataFrame([{"variation": v, "method": r.method, "epsilon": r.epsilon, "ci_low": r.ci_low,
                          "ci_high": r.ci_high, "n": r.n, "note": r.note} for v, r in rows])


def per_product_elasticities(
    df: pd.DataFrame,
    pool_epsilon: float | None = None,
    min_obs: int = 4,
    min_price_levels: int = 3,
) -> tuple[pd.DataFrame, float]:
    """Per-product log-log elasticities, partial-pooled toward the pooled estimate.

    With ~13 months per product, raw per-product slopes are extremely noisy
    (here SD ~ 10, range -30..+50). We shrink each product's estimate toward the
    pooled FE elasticity by its own precision (empirical-Bayes / James-Stein):

        eps_i_shrunk = w_i * eps_i_raw + (1 - w_i) * eps_pool,
        w_i = tau^2 / (tau^2 + se_i^2),

    where tau^2 (between-product variance) is estimated by method of moments.
    Products with too few observations or no price variation are unestimable and
    fall back to the pooled elasticity.

    Returns (table, pool_epsilon). `table` has eps_raw, se, shrink_w, eps (final).
    """
    if pool_epsilon is None:
        pool_epsilon = fixed_effects(df).epsilon

    recs = []
    for pid, g in df.groupby("product_id"):
        if len(g) < min_obs or g["log_p"].nunique() < min_price_levels:
            recs.append((pid, len(g), np.nan, np.nan))
            continue
        m = smf.ols("log_q ~ log_p", data=g).fit()
        recs.append((pid, len(g), m.params["log_p"], m.bse["log_p"]))
    e = pd.DataFrame(recs, columns=["product_id", "n", "eps_raw", "se"])

    est = e["eps_raw"].notna()
    tau2 = max(0.0, e.loc[est, "eps_raw"].var(ddof=1) - (e.loc[est, "se"] ** 2).mean())
    e["shrink_w"] = tau2 / (tau2 + e["se"] ** 2)
    e["eps"] = np.where(est, e["shrink_w"] * e["eps_raw"] + (1 - e["shrink_w"]) * pool_epsilon,
                        pool_epsilon)
    return e, pool_epsilon


def compare_all(df: pd.DataFrame) -> pd.DataFrame:
    """The headline estimators in one tidy table (see `specification_grid` for all)."""
    rows = [naive_ols(df), iv_2sls(df), fixed_effects(df), fe_iv(df), dml_plr(df)]
    return pd.DataFrame(
        [{"method": r.method, "epsilon": r.epsilon, "ci_low": r.ci_low,
          "ci_high": r.ci_high, "n": r.n, "note": r.note} for r in rows]
    )


if __name__ == "__main__":
    from .data import load_prepared

    d = load_prepared()
    print(price_variance_decomposition(d))
    print(specification_grid(d).to_string(index=False))
