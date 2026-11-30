"""Check the SQL-to-table path against independent OLS, 2SLS and FE fits."""

from contextlib import closing
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import pytest
from linearmodels import IV2SLS, PanelOLS
import statsmodels.api as sm
import statsmodels.formula.api as smf

from examples.multiple_databases import example_models, example_table
from lattab import fit_regression, regression_table


@pytest.fixture(scope="module")
def databases(tmp_path_factory):
    directory = tmp_path_factory.mktemp("databases")
    return directory, *example_models(directory)


def read_database(directory, name):
    with closing(sqlite3.connect(directory / f"{name}.sqlite")) as db:
        return pd.read_sql_query("SELECT * FROM observations", db)


def cells(tex):
    return [
        [cell.strip() for cell in line.strip()[:-2].split("&")]
        for line in tex.splitlines() if line.rstrip().endswith(r"\\")
    ]


def iv_reference(y, x, z):
    """Project on all instruments; form HC0 scores using structural residuals."""
    projected = z @ np.linalg.lstsq(z, x, rcond=None)[0]
    beta = np.linalg.lstsq(projected, y, rcond=None)[0]
    scores = projected * (y - x @ beta)[:, None]
    bread = np.linalg.inv(projected.T @ projected)
    return beta, np.sqrt(np.diag(bread @ (scores.T @ scores) @ bread))


@pytest.mark.parametrize("column", [0, 1, 2, 3, 4])
def test_database_estimates_and_standard_errors(databases, column):
    directory, fitted, _ = databases
    model = fitted[column]
    result = model.result
    if column == 4:
        panel = read_database(directory, "grunfeld")
        reference = smf.ols("invest ~ value + capital + C(firm) + C(year)", panel).fit(
            cov_type="cluster", cov_kwds={"groups": panel.firm, "use_correction": False},
        )
        names = ["value", "capital"]
        beta, se = reference.params[names], reference.bse[names]
        assert model.cluster_counts == (11,)
        assert result.rsquared == pytest.approx(reference.rsquared)
    else:
        data = read_database(directory, "mroz" if column == 3 else "card").dropna(subset=["lwage"])
        assert len(data) == (428 if column == 3 else 3010)
        controls = ["exper", "expersq"] + (["smsa66", "south66"] if column == 2 else [])
        included = sm.add_constant(data[controls])
        x = np.column_stack([included, data.educ])
        names = ["exper", "expersq", "educ"]
        if column == 0:
            reference = sm.OLS(data.lwage, x).fit(cov_type="HC0")
            beta, se = np.asarray(reference.params), np.asarray(reference.bse)
        else:
            excluded = data[["motheduc", "fatheduc"]] if column == 3 else data[["nearc4"]]
            z = np.column_stack([included, excluded])
            beta, se = iv_reference(data.lwage.to_numpy(), x, z)
        beta, se = beta[[1, 2, -1]], se[[1, 2, -1]]
    np.testing.assert_allclose(result.params[names], beta, rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(result.std_errors[names], se, rtol=1e-7, atol=1e-10)


def test_three_databases_in_one_table(databases):
    directory, models, headings = databases
    assert {p.stem for p in directory.glob("*.sqlite")} == {"card", "mroz", "grunfeld"}
    assert len(read_database(directory, "mroz")) == 753
    tex = example_table(models, headings)
    saved = Path(__file__).resolve().parents[1] / "examples" / "multiple_databases.tex"
    assert tex + "\n" == saved.read_text(encoding="utf-8")
    rows = cells(tex)
    lookup = {r[0]: r[1:] for r in rows}
    assert rows[0][1:] == [r"\multicolumn{3}{c}{Card}", "Mroz", "Grunfeld"]
    assert rows[1][1:] == headings
    assert lookup["Experience controls"] == [r"$\checkmark$"] * 4 + [""]
    assert lookup["Obs."] == ["3010", "3010", "3010", "428", "220"]
    assert lookup["Est."] == ["OLS", "2SLS", "2SLS", "2SLS", "OLS"]
    assert lookup["Dep. var."] == ["Log wage"] * 4 + ["Investment"]
    custom = dict((row[0], row[1:]) for row in cells(regression_table(
        models, rename={"Dependent variable": "$y$", "Estimator": "Method"},
    )))
    assert custom["$y$"] == ["lwage"] * 4 + ["invest"]
    assert custom["Method"] == lookup["Est."]
    assert lookup["Schooling"] == ["0.093***", "0.259***", "0.141**", "0.061*", ""]
    assert rows[rows.index(["Schooling", *lookup["Schooling"]]) + 1] == [
        "", "(0.004)", "(0.034)", "(0.061)", "(0.033)", "",
    ]
    assert lookup["Capital"] == ["", "", "", "", "0.351***"]
    assert lookup["Metro (1966) FE"] == ["", "", r"$\checkmark$", "", ""]
    assert lookup["Firm FE"] == lookup["Year FE"] == ["", "", "", "", r"$\checkmark$"]
    assert lookup["Clusters (groups)"] == ["", "", "", "", "Firm (11)"]
    assert lookup["Excluded instruments"] == ["", "nearc4", "nearc4", "motheduc, fatheduc", ""]
    assert lookup["First stage (Schooling)"] == [
        "", r"$\chi^2(1)=59.070$", r"$\chi^2(1)=11.469$", r"$\chi^2(2)=100.224$", "",
    ]
    assert lookup["Partial $R^2$ (Schooling)"] == ["", "0.019", "0.004", "0.208", ""]
    assert lookup["$R^2$"] == ["0.196", "-0.376", "0.179", "0.136", "0.953"]


def test_mixed_native_models(databases):
    directory, models, _ = databases
    data = read_database(directory, "grunfeld")
    panel = PanelOLS.from_formula(
        "invest ~ 1 + value + capital + EntityEffects + TimeEffects", data.set_index(["firm", "year"]),
    ).fit()
    logit = smf.logit("inlf ~ educ", read_database(directory, "mroz")).fit(disp=False)
    raw_iv = models[1].result
    rows = cells(regression_table([logit, raw_iv, panel, models[4]], keep=["educ", "capital"], stars=()))
    lookup = {r[0]: r[1:] for r in rows}
    assert rows[0] == ["", "(1)", "(2)", "(3)", "(4)"]
    assert lookup["Dep. var."] == ["inlf", "lwage", "invest", "invest"]
    assert lookup["Est."] == ["Logit", "2SLS", "PanelOLS", "OLS"]
    assert lookup["SE type"][2] == "Unadjusted"
    assert lookup["educ"] == [f"{logit.params['educ']:.3f}", f"{raw_iv.params['educ']:.3f}", "", ""]
    assert lookup["capital"] == ["", "", "0.351", "0.351"]
    assert lookup["firm FE"] == lookup["year FE"] == ["", "", "Yes", "Yes"]
    assert lookup["Pseudo $R^2$"] == [f"{logit.prsquared:.3f}", "", "", ""]
    assert lookup["$R^2$"] == ["", f"{raw_iv.rsquared:.3f}", "0.953", "0.953"]


def test_multiple_endogenous_effects_clusters_and_missing_values():
    rng = np.random.default_rng(12)
    n = 360
    z1, z2, x, err = rng.normal(size=(4, n))
    d1, d2 = 2 * z1 + err, z2 - err
    frame = pd.DataFrame({
        "y": 0.5 * d1 + d2 + x + err + rng.normal(size=n),
        "x": x, "d1": d1, "d2": d2, "z1": z1, "z2": z2,
        "a": rng.integers(0, 5, n), "b": rng.integers(0, 7, n),
        "c": pd.Categorical(rng.choice(["x", "y", "z"], n), categories=["x", "y", "z", "unused"]),
        "g": np.tile(np.arange(15), 24), "h": np.repeat(np.arange(24), 15),
        "unused": np.nan,
    }, index=np.arange(n) + 10)
    for idx, name in enumerate(["y", "x", "d1", "z1", "a", "c", "g"], 10):
        frame.loc[idx, name] = np.nan
    before = frame.copy()
    fit = fit_regression(frame, "y", "x", endogenous=["d1", "d2"], instruments=["z1", "z2"],
                         fixed_effects=["a", "b", "c"], clusters=["h", "g"])
    pd.testing.assert_frame_equal(frame, before)
    used = frame.drop(columns="unused").dropna().copy()
    used["c"] = used.c.cat.remove_unused_categories()
    reference = IV2SLS.from_formula(
        "y ~ 1 + x + C(a) + C(b) + C(c) + [d1 + d2 ~ z1 + z2]", used,
    ).fit(cov_type="clustered", clusters=used[["h", "g"]])
    terms = ["x", "d1", "d2"]
    assert fit.result.nobs == n - 7
    assert fit.cluster_counts == (24, 15)
    np.testing.assert_allclose(fit.result.params[terms], reference.params[terms])
    np.testing.assert_allclose(fit.result.std_errors[terms], reference.std_errors[terms])
    rows = cells(regression_table([fit], keep=["d2", "d1"], stars=(), show_first_stage=True))
    assert [r[0] for r in rows[3:7]] == ["d2", "", "d1", ""]
    assert {"First stage (d1)", "First stage (d2)"} <= {r[0] for r in rows}


def test_first_stage_reference_distribution(databases):
    directory, _, _ = databases
    data = read_database(directory, "mroz")
    fit = fit_regression(data, "lwage", ["exper", "expersq"], endogenous="educ",
                         instruments=["motheduc", "fatheduc"], cov_type="unadjusted")
    first_stage = smf.ols("educ ~ exper + expersq + motheduc + fatheduc", data.dropna(subset=["lwage"])).fit()
    # linearmodels defaults to ML (HC0) scaling with debiased=False.
    ref = first_stage.f_test("motheduc = fatheduc = 0").fvalue * first_stage.nobs / first_stage.df_resid
    tex = regression_table([fit], show_first_stage=True, full=False)
    assert f"$F(2,423)={ref:.3f}$" in tex


def test_nested_fixed_effects_and_absorbed_instrument(databases):
    directory, _, _ = databases
    data = read_database(directory, "card")
    data["location"] = 2 * data.smsa66 + data.south66
    iv = dict(endogenous="educ", instruments="nearc4")
    nested = fit_regression(data, "lwage", "exper", fixed_effects=["south66", "location"], **iv)
    reference = IV2SLS.from_formula("lwage ~ 1 + exper + C(location) + [educ ~ nearc4]", data).fit()
    for name in ("params", "std_errors"):
        terms = ["educ", "exper"]
        np.testing.assert_allclose(getattr(nested.result, name)[terms], getattr(reference, name)[terms])
    # Such an instrument provides no variation conditional on the effects.
    with pytest.raises(ValueError, match="full column rank"):
        fit_regression(data, "lwage", "exper", endogenous="educ", instruments="south66",
                       fixed_effects="location")


@pytest.mark.parametrize(("spec", "message"), [
    ({"endogenous": "d"}, "instrument"),
    ({"instruments": "z"}, "instrument"),
    ({"endogenous": ["d", "x"], "instruments": "z"}, "instrument"),
    ({"exog": "d", "endogenous": "d", "instruments": "z"}, "distinct"),
    ({"fixed_effects": ["f", "f"]}, "duplicate"),
    ({"clusters": "x", "cov_type": "robust"}, "cluster"),
    ({"clusters": "f"}, "two groups"),
    ({"exog": "missing"}, "missing"),
])
def test_invalid_specifications(spec, message):
    data = pd.DataFrame({"y": [1, 4, 2], "x": [2, 3, 1], "d": [2, 1, 3], "z": [0, 1, 1], "f": 1})
    with pytest.raises(ValueError, match=message):
        fit_regression(data, "y", **spec)


def test_infinite_values_and_empty_sample():
    data = pd.DataFrame({"y": [1.0, 2.0], "x": [np.inf, np.nan]})
    with pytest.raises(ValueError, match="finite"):
        fit_regression(data, "y", "x")
    with pytest.raises(ValueError, match="no complete"):
        fit_regression(data.iloc[1:], "y", "x")


def test_five_model_confidence_intervals_and_summary(databases, tmp_path):
    import shutil
    import subprocess

    _, models, headings = databases
    selected = ["Within $R^2$", "Clusters", "Observations", "$R^2$"]
    tables = [example_table(models, headings, inference=mode, summary_stats=selected,
                            stat_digits={"Within $R^2$": 5, "$R^2$": 2})
              for mode in ("se", "ci")]
    rows = cells(tables[1])
    assert [r[0] for r in rows[-4:]] == ["Within $R^2$", "Clusters", "Obs.", "$R^2$"]
    assert rows[-4][1:] == [""] * 4 + [f"{models[-1].result.absorbed_rsquared:.5f}"]
    assert rows[-3][1:] == [""] * 4 + ["11"]
    assert rows[-1][1:] == [f"{m.result.rsquared:.2f}" for m in models]
    for term, label in [("educ", "Schooling"), ("capital", "Capital"), ("value", "Firm value")]:
        i = next(i for i, row in enumerate(rows) if row[0] == label)
        for j, model in enumerate(models, 1):
            if term in model.terms:
                lo, hi = model.result.conf_int().loc[term]
                assert rows[i + 1][j] == f"[{lo:.3f}, {hi:.3f}]"
            else:
                assert rows[i + 1][j] == ""
    if shutil.which("pdflatex"):
        for j, table in enumerate(tables):
            path = tmp_path / f"table{j}.tex"
            path.write_text(r"\documentclass{article}\usepackage{amssymb,booktabs}\begin{document}"
                            + table + r"\end{document}")
            subprocess.run(["pdflatex", "-halt-on-error", "-interaction=batchmode", path.name],
                           cwd=tmp_path, check=True, capture_output=True)
