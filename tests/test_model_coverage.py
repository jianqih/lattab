"""Probit and GLM coverage in regression_table."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from lattab import regression_table


def rows(tex):
    return [[cell.strip() for cell in line.strip()[:-2].split("&")]
            for line in tex.splitlines() if line.rstrip().endswith(r"\\")]


@pytest.fixture(scope="module")
def binary_fit():
    rng = np.random.default_rng(11)
    x, z = rng.normal(size=(2, 240))
    latent = 0.8 * x - 0.5 * z + rng.normal(size=240)
    y = (latent > 0).astype(float)
    design = pd.DataFrame({"x": x, "z": z})
    return sm.Probit(y, sm.add_constant(design)).fit(disp=False, cov_type="HC0")


def test_probit_table_matches_fitted_result(binary_fit):
    tex = regression_table(
        [binary_fit], show_model_info=True, digits=8,
        summary_stats=["Observations", "Pseudo $R^2$"],
    )
    table = rows(tex)
    assert ["Est.", "Probit"] in table
    assert ["Pseudo $R^2$", f"{binary_fit.prsquared:.8f}"] in table
    assert ["Observations", "240"] in table
    for key in ("x", "z", "const"):
        index = next(i for i, row in enumerate(table) if row[0] == key)
        stars = "*" * sum(binary_fit.pvalues[key] < c for c in (0.1, 0.05, 0.01))
        assert table[index][1] == f"{binary_fit.params[key]:.8f}{stars}"
        assert table[index + 1][1] == f"({binary_fit.bse[key]:.8f})"


def test_probit_average_marginal_effects(binary_fit):
    margins = binary_fit.get_margeff(at="overall", method="dydx")
    tex = regression_table([binary_fit], marginal_effects=True, digits=8, full=False)
    table = rows(tex)
    # the event-probability header names the fitted outcome
    assert table[1][1] == "Pr(y = 1)"
    for i, key in enumerate(("x", "z")):
        index = next(j for j, row in enumerate(table) if row[0] == key)
        stars = "*" * sum(margins.pvalues[i] < c for c in (0.1, 0.05, 0.01))
        assert table[index][1] == f"{margins.margeff[i]:.8f}{stars}"
        assert table[index + 1][1] == f"({margins.margeff_se[i]:.8f})"


def test_glm_poisson_table_matches_fitted_result():
    rng = np.random.default_rng(13)
    x = rng.normal(size=200)
    design = sm.add_constant(pd.DataFrame({"x": x}))
    counts = rng.poisson(np.exp(0.3 + 0.5 * x))
    fitted = sm.GLM(counts, design, family=sm.families.Poisson()).fit(cov_type="HC0")

    tex = regression_table(
        [fitted], show_model_info=True, digits=8,
        summary_stats=["Observations", "Pseudo $R^2$"],
    )
    table = rows(tex)
    assert ["Est.", "GLM (Poisson)"] in table
    # GLMResults has no pseudo R-squared: the requested row is blank, not missing
    assert any(row[0] == "Pseudo $R^2$" and row[1] == "" for row in table)
    assert ["Observations", "200"] in table
    for key in ("x", "const"):
        index = next(i for i, row in enumerate(table) if row[0] == key)
        stars = "*" * sum(fitted.pvalues[key] < c for c in (0.1, 0.05, 0.01))
        assert table[index][1] == f"{fitted.params[key]:.8f}{stars}"
        assert table[index + 1][1] == f"({fitted.bse[key]:.8f})"


def test_glm_and_probit_side_by_side(binary_fit):
    rng = np.random.default_rng(13)
    x = rng.normal(size=200)
    counts = rng.poisson(np.exp(0.3 + 0.5 * x))
    poisson = sm.GLM(counts, sm.add_constant(pd.DataFrame({"x": x})),
                     family=sm.families.Poisson()).fit()
    tex = regression_table(
        [poisson, binary_fit], model_names=["Poisson", "Probit"], digits=8,
    )
    table = rows(tex)
    # terms align by name across estimators; absent estimates leave blank cells
    z_row = next(row for row in table if row[0] == "z")
    assert z_row[1] == "" and z_row[2] != ""
    assert ["Observations", "200", "240"] in table
