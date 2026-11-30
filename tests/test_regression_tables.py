"""Compare the exported table cells with the fitted results that supply them."""

import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

from lattab import regression_table


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(37)
    group = np.repeat(np.arange(12), 8)
    x, z = rng.normal(size=(2, len(group)))
    scale = 0.4 + 0.3 * np.abs(x)
    group_effect = rng.normal(scale=0.5, size=12)[group]
    y = 1 + 0.8 * x - 0.55 * z + group_effect + scale * rng.normal(size=len(group))
    return pd.DataFrame({"y": y, "x": x, "z": z, "group": group, "weight": scale**-2})


@pytest.fixture(scope="module")
def fits(data):
    ols = smf.ols("y ~ x + z", data)
    fitted = ols.fit()
    design = sm.add_constant(data[["x", "z"]].to_numpy())
    distance = np.abs(np.subtract.outer(np.arange(len(data)), np.arange(len(data))))
    return {
        "OLS": fitted,
        "HC3": ols.fit(cov_type="HC3"),
        "cluster": ols.fit(cov_type="cluster", cov_kwds={"groups": data["group"]}),
        "WLS": smf.wls("y ~ x + z", data, weights=data["weight"]).fit(),
        "GLS": smf.gls("y ~ x + z", data, sigma=0.4**distance).fit(),
        "group effects and interaction": smf.ols("y ~ x * z + C(group)", data).fit(),
        "no intercept": smf.ols("y ~ x + z - 1", data).fit(),
        "NumPy OLS": sm.OLS(data["y"].to_numpy(), design).fit(),
        "post-fit HC3": fitted.get_robustcov_results(cov_type="HC3"),
    }


def table_rows(tex):
    """Read ordinary alignment rows in these fixtures, retaining empty cells."""
    return [
        [cell.strip() for cell in line.strip().removesuffix(r"\\").split("&")]
        for line in tex.splitlines()
        if line.rstrip().endswith(r"\\")
    ]


def expected_stars(pvalue):
    if pvalue < 0.01:
        return "***"
    if pvalue < 0.05:
        return "**"
    if pvalue < 0.10:
        return "*"
    return ""


@pytest.mark.parametrize("spec", [
    "OLS", "HC3", "cluster", "WLS", "GLS", "group effects and interaction",
    "no intercept", "NumPy OLS", "post-fit HC3",
])
def test_export_matches_fitted_model(spec, fits):
    model = fits[spec]
    rows = table_rows(regression_table([model], digits=5, full=False))
    assert rows[0] == ["", model.model.endog_names]
    names = model.model.exog_names
    assert len(rows) == 1 + 2 * len(names) + 2
    term_names = [row[0] for row in rows]
    for name, coef, se, p in zip(names, model.params, model.bse, model.pvalues):
        assert name in term_names, name
        i = term_names.index(name)
        assert rows[i] == [name, f"{coef:.5f}{expected_stars(p)}"]
        assert rows[i + 1] == ["", f"({se:.5f})"]
    assert rows[-2:] == [
        ["Observations", str(int(model.nobs))],
        ["$R^2$", f"{model.rsquared:.5f}"],
    ]


def test_two_specifications_align_terms_and_samples(data):
    small = smf.ols("y ~ x", data).fit()
    large = smf.ols("y ~ x + z", data.iloc[4:]).fit()
    tex = regression_table(
        [small, large], model_names=["Base_model", r"$\Delta$ full"],
        show_const=False, rename={"z": "$z$"}, extra_rows={"SE type": ["OLS", "OLS"]},
        digits=4, stars=(), full=False,
    )
    assert table_rows(tex) == [
        ["", r"Base\_model", r"$\Delta$ full"],
        ["x", f"{small.params['x']:.4f}", f"{large.params['x']:.4f}"],
        ["", f"({small.bse['x']:.4f})", f"({large.bse['x']:.4f})"],
        ["$z$", "", f"{large.params['z']:.4f}"],
        ["", "", f"({large.bse['z']:.4f})"],
        ["Observations", "96", "92"],
        ["$R^2$", f"{small.rsquared:.4f}", f"{large.rsquared:.4f}"],
        ["SE type", "OLS", "OLS"],
    ]


def test_star_counts_at_and_around_cutoffs():
    # Supply exact p-values through the public results interface.
    pvalues = pd.Series([0.12, 0.10, 0.08, 0.05, 0.03, 0.01, 0.005],
                        index=list("abcdefg"))
    result = SimpleNamespace(params=pvalues * 0 + 1, bse=pvalues * 0 + 0.2,
                             pvalues=pvalues, nobs=50, rsquared=0.1)
    rows = table_rows(regression_table([result], model_names=["M"], full=False))
    assert [row[1] for row in rows[1:-2:2]] == [
        "1.000", "1.000", "1.000*", "1.000*", "1.000**", "1.000**", "1.000***",
    ]
    custom = table_rows(regression_table(
        [result], model_names=["M"], stars=(0.05, 0.01), full=False,
    ))
    assert [row[1] for row in custom[1:-2:2]] == [
        "1.000", "1.000", "1.000", "1.000", "1.000*", "1.000*", "1.000**",
    ]


def test_named_statistics_align_by_label_without_model_metadata():
    result = SimpleNamespace(
        params=pd.Series([1.2, -0.4], index=[20, 10]),
        bse=pd.Series([0.3, 0.1], index=[10, 20]),
        pvalues=pd.Series([0.2, 0.02], index=[10, 20]),
        nobs=50, rsquared=0.1,
    )
    rows = table_rows(regression_table([result], full=False))
    assert rows[:5] == [
        ["", "Model 1"], ["20", "1.200**"], ["", "(0.100)"],
        ["10", "-0.400"], ["", "(0.300)"],
    ]


def test_model_columns_require_one_heading_each(fits):
    with pytest.raises(ValueError, match="at least one"):
        regression_table([])
    with pytest.raises(ValueError, match="one name per model"):
        regression_table([fits["OLS"], fits["WLS"]], model_names=["OLS"])


def test_regression_double_outer(fits):
    models = [fits["OLS"], fits["WLS"]]
    default = regression_table(models, full=False)
    tex = regression_table(models, style="double-outer", full=False)
    assert [line.strip() for line in default.splitlines() if line.strip().startswith(r"\hline")] == [
        r"\hline\hline",
    ] * 4
    assert [line.strip() for line in tex.splitlines() if line.strip().startswith(r"\hline")] == [
        r"\hline\hline", r"\hline", r"\hline", r"\hline\hline",
    ]
    assert table_rows(tex) == table_rows(default)


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex is unavailable")
@pytest.mark.parametrize("style", [None, "double-outer"])
def test_two_model_table_compiles(fits, tmp_path, style):
    tex = regression_table(
        [fits["OLS"], fits["WLS"]], model_names=["OLS", "WLS"], style=style,
        extra_rows={"Sample & cost": ["R&D_1 (50%)", "$25"], "Cutoff": [r"$\alpha$ & 5%", ""]},
    )
    assert r"Sample \& cost & R\&D\_1 (50\%) & \$25" in tex
    assert r"Cutoff & $\alpha$ \& 5\% & " in tex
    source = tmp_path / "table.tex"
    source.write_text(
        "\\documentclass{article}\n\\begin{document}\n" + tex + "\n\\end{document}\n",
        encoding="utf-8",
    )
    run = subprocess.run(
        ["pdflatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode", source.name],
        cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        timeout=30,
    )
    assert run.returncode == 0, run.stdout
    assert (tmp_path / "table.pdf").stat().st_size > 0
