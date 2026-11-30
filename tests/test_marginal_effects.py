"""Average derivatives and inference for binary and multinomial probabilities."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from lattab import regression_table


def rows(tex):
    return [[cell.strip() for cell in line.strip()[:-2].split("&")]
            for line in tex.splitlines() if line.rstrip().endswith(r"\\")]


@pytest.mark.parametrize("pandas_input", [True, False])
@pytest.mark.parametrize("n_outcomes", [2, 3])
def test_average_marginal_effects(pandas_input, n_outcomes):
    rng = np.random.default_rng(62)
    x, z = rng.normal(size=(2, 240))
    design = np.column_stack((x, np.ones(len(x)), z))
    logits = np.column_stack((x, z, -x - z))[:, :n_outcomes]
    categories = (logits + rng.gumbel(size=logits.shape)).argmax(axis=1)
    y = categories
    if pandas_input:
        design = pd.DataFrame(design, columns=["x", "intercept", "z"])
        y = pd.Series(y, name="choice")
        if n_outcomes == 3:
            y = pd.Series(pd.Categorical.from_codes(categories, ["Z", "B_alt", "A"],
                                                     ordered=True), name="choice")
    model_type = sm.Logit if n_outcomes == 2 else sm.MNLogit
    fitted = model_type(y, design).fit(disp=False, cov_type="HC0")
    margins = fitted.get_margeff(at="overall")
    cols = 1 if n_outcomes == 2 else n_outcomes
    coefs = margins.margeff.reshape(2, cols)
    errors = margins.margeff_se.reshape(2, cols)
    pvalues = margins.pvalues.reshape(2, cols)
    ci = margins.conf_int().reshape(2, 2, cols)
    grouped = ["Choice model"]
    options = dict(marginal_effects=True, model_names=grouped, digits=8, full=False)
    se_rows = rows(regression_table([fitted], **options))
    ci_rows = rows(regression_table([fitted], inference="ci", **options))
    outcomes = ["1"] if cols == 1 else ([r"Z", r"B\_alt", "A"] if pandas_input else ["0", "1", "2"])
    y_name = "choice" if pandas_input else "y"
    assert se_rows[1] == ["AME on probability", *[f"Pr({y_name} = {c})" for c in outcomes]]
    assert se_rows[0] == ["", grouped[0] if cols == 1 else r"\multicolumn{3}{c}{Choice model}"]
    assert not any(row[0] in {"intercept", "const"} for row in se_rows)
    assert ["Observations", *([str(len(x))] * cols)] in se_rows
    for i, name in enumerate([fitted.model.exog_names[0], fitted.model.exog_names[2]]):
        ix = next(ix for ix, row in enumerate(se_rows) if row[0] == name)
        for j in range(cols):
            stars = "*" * sum(pvalues[i, j] < cutoff for cutoff in [0.1, 0.05, 0.01])
            assert se_rows[ix][j+1] == f"{coefs[i, j]:.8f}{stars}"
            assert se_rows[ix+1][j+1] == f"({errors[i, j]:.8f})"
            assert ci_rows[ix+1][j+1] == f"[{ci[i, 0, j]:.8f}, {ci[i, 1, j]:.8f}]"
        if cols > 1:
            printed = [float(v.rstrip("*")) for v in se_rows[ix][1:]]
            assert abs(sum(printed)) < 2e-8


def test_reject_average_marginal_effects_for_ols():
    design = sm.add_constant(np.arange(6))
    ols = sm.OLS(np.array([1, 1, 2, 2, 3, 5]), design).fit()
    with pytest.raises(ValueError, match="Logit, Probit or MNLogit"):
        regression_table([ols], marginal_effects=True)
