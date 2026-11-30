"""Check IV absorption against the full explicit-indicator specification."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from lattab import fit_regression, regression_table


def sample():
    rng = np.random.default_rng(349)
    n = 360
    f = rng.integers(0, 15, n)
    t = rng.integers(0, 8, n)
    f[0] = 15  # Preserve the singleton and full-sample covariance normalization.
    x, z, w, u, v = rng.normal(size=(5, n))
    d = z + w + u + f / 3
    y = 2 * d + x + u + v + f + t
    return pd.DataFrame(dict(y=y, d=d, x=x, z=z, w=w, f=f, t=t, h=f % 7))


@pytest.mark.parametrize("cov", [dict(clusters=["f", "t"]), dict(cov_type="unadjusted"),
                                  dict(cov_type="robust")])
def test_absorbed_iv_matches_indicator_specification(cov):
    data = sample()
    spec = dict(dependent="y", exog="x", endogenous="d", instruments=["z", "w"],
                fixed_effects=["f", "t"], **cov)
    explicit = fit_regression(data, **spec)
    within = fit_regression(data, **spec, absorb_iv=True)
    terms = ["x", "d"]
    assert list(within.terms) == terms
    assert within.result.nobs == explicit.result.nobs == len(data)
    np.testing.assert_allclose(within.result.params, explicit.result.params[terms], atol=1e-9)
    np.testing.assert_allclose(within.result.cov, explicit.result.cov.loc[terms, terms], atol=1e-9)
    assert within.rsquared_inclusive == pytest.approx(explicit.result.rsquared)
    assert within.rsquared_within == within.result.rsquared
    a, b = within.first_stage_diagnostics, explicit.result.first_stage.diagnostics
    np.testing.assert_allclose(a.drop(columns="f.dist"), b.drop(columns="f.dist"), atol=1e-8)
    assert a.at["d", "f.dist"] == b.at["d", "f.dist"]
    table = regression_table([within], show_first_stage=True,
                             summary_stats=["$R^2$", "Within $R^2$"])
    assert f"$R^2$ & {within.rsquared_inclusive:.3f}" in table
    assert f"Within $R^2$ & {within.rsquared_within:.3f}" in table
    assert f"={b.at['d', 'f.stat']:.3f}$" in table


def test_absorbed_iv_without_controls_and_absorbed_instrument():
    data = sample()
    spec = dict(dependent="y", endogenous="d", instruments="z", fixed_effects=["f", "t"])
    a = fit_regression(data, **spec, absorb_iv=True)
    b = fit_regression(data, **spec)
    assert a.result.params["d"] == pytest.approx(b.result.params["d"])
    assert a.first_stage_diagnostics.at["d", "f.stat"] == pytest.approx(
        b.first_stage_diagnostics.at["d", "f.stat"])
    with pytest.raises(ValueError, match="no within-effect variation"):
        fit_regression(data.assign(z=data.f), **spec, absorb_iv=True)
    with pytest.raises(ValueError, match="full column rank"):
        fit_regression(data.assign(z=data.f + data.x), exog="x", **spec, absorb_iv=True)


def test_three_effect_unadjusted_iv_reports_wald_reference():
    data = sample()
    data["h"] = data.index % 5
    spec = dict(dependent="y", exog="x", endogenous="d", instruments=["w", "z"],
                fixed_effects=["f", "t", "h"], cov_type="unadjusted")
    a = fit_regression(data, **spec, absorb_iv=True).first_stage_diagnostics.loc["d"]
    b = fit_regression(data, **spec).first_stage_diagnostics.loc["d"]
    assert a["f.dist"] == "chi2(2)"
    assert a["f.stat"] == pytest.approx(2 * b["f.stat"])
    assert a["f.pval"] == pytest.approx(chi2.sf(a["f.stat"], 2))
