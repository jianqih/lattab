import numpy as np
import pandas as pd
import pytest

from lattab import fit_regression, fit_regressions


def test_common_observations_precede_fitting():
    rng = np.random.default_rng(140)
    data = pd.DataFrame(rng.normal(size=(90, 5)), columns=["y", "x", "w", "d", "z"])
    data["d"] += 2 * data.z
    data["firm"] = np.arange(len(data)) % 9
    data["group"] = data.firm.astype(float)
    data["unused"] = np.nan
    data.loc[0, "group"] = np.nan
    data.loc[1, "w"] = np.nan
    data.index = np.repeat(np.arange(45), 2)
    specs = [dict(dependent="y", exog="x", clusters="group"),
             dict(dependent="y", exog="w", endogenous="d", instruments="z", fixed_effects="firm")]
    assert [fit.result.nobs for fit in fit_regressions(data, specs)] == [89, 89]
    manual = data.iloc[2:]
    for model, spec in zip(fit_regressions(data, specs, common_sample=True), specs):
        reference = fit_regression(manual, **spec)
        pd.testing.assert_series_equal(model.result.resids, reference.result.resids)
        pd.testing.assert_series_equal(model.result.params, reference.result.params)
        assert model.result.nobs == 88
    data.loc[:, "z"] = np.nan
    with pytest.raises(ValueError, match="common"):
        fit_regressions(data, specs, common_sample=True)
