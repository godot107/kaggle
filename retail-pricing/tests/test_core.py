"""Estimators recover a known elasticity on synthetic panels; pricing math is right."""
import numpy as np
import pandas as pd
import pytest

from src import elasticity as el
from src import optimize as opt

TRUE_EPS = -2.0


def panel(n_products=40, n_months=18, seed=0, confound=True):
    """Products with very different price levels (the between-product trap), within-product price
    changes driven partly by a competitor-price instrument and, if `confound`, partly by the demand shock."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_products):
        level = rng.normal(4, 1)                      # log price level: cheap vs expensive products
        appeal = 3 + 0.9 * level + rng.normal(0, 0.3)  # pricier products also sell more units (between-product confound)
        for t in range(n_months):
            comp = [rng.normal(0, 0.15) for _ in range(3)]
            shock = rng.normal(0, 0.2)
            dp = 0.5 * sum(comp) / 3 + (0.3 * shock if confound else 0) + rng.normal(0, 0.05)
            log_p = level + dp
            log_q = appeal + TRUE_EPS * dp + shock
            month = t % 12 + 1
            rows.append({"product_id": f"p{i}", "period": 2017 * 12 + t, "month": month, "log_p": log_p,
                         "log_q": log_q, "unit_price": np.exp(log_p), "qty": np.exp(log_q),
                         **{f"log_comp_{k + 1}": level + c for k, c in enumerate(comp)}})
    df = pd.DataFrame(rows)
    for c in el.CONTROLS:                             # controls: noise, so they shouldn't matter
        if c not in df:
            df[c] = rng.normal(0, 1, len(df))
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    return df


def test_naive_is_fooled_by_between_product_variation():
    r = el.naive_ols(panel())
    assert r.epsilon > -1                             # looks inelastic, like the real data


def test_fixed_effects_recovers_elasticity_without_within_confounding():
    r = el.fixed_effects(panel(confound=False), time_effects=False)
    assert r.ci_low < TRUE_EPS < r.ci_high


def test_fe_iv_recovers_elasticity_under_within_confounding():
    df = panel(n_products=60, confound=True)
    iv = el.fe_iv(df, time_effects=False, controls=False)
    fe = el.fixed_effects(df, time_effects=False)
    assert iv.ci_low < TRUE_EPS < iv.ci_high
    assert abs(iv.epsilon - TRUE_EPS) < abs(fe.epsilon - TRUE_EPS)   # FE is biased by the shock, IV is not


def test_dml_recovers_elasticity():
    r = el.dml_plr(panel(confound=False), n_rep=2)
    assert r.ci_low < TRUE_EPS < r.ci_high


def test_variance_decomposition_sums_to_one():
    v = el.price_variance_decomposition(panel())
    assert v["between"] + v["within"] == pytest.approx(1.0)
    assert v["between"] > 0.9


def test_closed_form_matches_numeric_optimum():
    c, eps = 20.0, -2.5
    A = opt.fit_intercept(45.0, 10.0, eps)
    assert opt.optimize_numeric(c, eps, A) == pytest.approx(opt.optimal_price(c, eps), rel=1e-4)


def test_price_rule_holds_when_inelastic_and_clips_moves():
    assert opt.price_rule(100.0, 60.0, -0.5) == 100.0
    assert opt.price_rule(100.0, 10.0, -1.5) == pytest.approx(75.0)    # p* = 30, clipped to -25%
    assert opt.price_rule(100.0, 90.0, -1.5) == pytest.approx(125.0)   # p* = 270, clipped to +25%


def test_regret_diagonal_is_non_negative_and_naive_row_is_zero():
    df = panel()
    E = {"naive": -0.2, "mid": -2.0, "high": -3.0}
    t = opt.regret_table(df, E, cost_frac=0.6)
    assert (t.loc["naive"].abs() < 1e-9).all()
    assert (np.diag(t.values) >= -1e-9).all()       # pricing on the true elasticity never loses
