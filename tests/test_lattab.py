import re

import pandas as pd

from lattab import BOOKTABS, DOUBLE_OUTER, HHLINE, RuleStyle, get_style, to_latex
from lattab.core import escape


def test_styles_resolve():
    assert get_style(None).name == "hline-hline"
    assert get_style("booktabs") is BOOKTABS
    assert get_style("double-outer") is DOUBLE_OUTER
    assert get_style(HHLINE).top == r"\hline\hline"
    custom = RuleStyle("mine", "\\A", "\\B", "\\C")
    assert get_style(custom).mid == "\\B"


def test_escape():
    assert escape("50%") == r"50\%"
    assert escape("a_b") == r"a\_b"
    assert escape("$x$") == r"\$x\$"


def test_escape_mixed():
    from lattab.core import escape_mixed

    assert escape_mixed("$\\Delta$ FFR") == r"$\Delta$ FFR"
    assert escape_mixed("$\\Delta$ UR_2") == r"$\Delta$ UR\_2"
    assert escape_mixed("plain_text") == r"plain\_text"


def test_dataframe_hline_hline():
    df = pd.DataFrame({"A": [1.0, 2.0], "B": [0.12345, 3.5]})
    out = to_latex(df, full=False)
    assert out.count(r"\hline\hline") == 3
    assert "1.000 & 0.123" in out


def test_dataframe_double_outer():
    df = pd.DataFrame({"A": [1]})
    out = to_latex(df, style="double-outer", full=False)
    assert out.splitlines()[1:-1] == [
        r"\hline\hline", r"A \\", r"\hline", r"1 \\", r"\hline\hline",
    ]


def test_booktabs_and_caption():
    df = pd.DataFrame({"x": [1.0]})
    out = to_latex(df, style="booktabs", caption="C", label="tab:x",
                   notes="n", full=True)
    assert r"\toprule" in out and r"\bottomrule" in out
    assert r"\caption{C}" in out and r"\label{tab:x}" in out
    assert r"\emph{Notes}: n" in out


def test_math_and_rename():
    df = pd.DataFrame({"d_y": [1.0]})
    out = to_latex(df, rename={"d_y": r"$\Delta y$"}, full=False)
    assert r"$\Delta y$" in out  # math header not escaped

    summary = df.agg(["count", "mean"])
    named = to_latex(summary, index=True, rename={"count": "Obs."}, full=False)
    assert "Obs. &" in named and "mean &" in named

def test_missing_values_render_blank_and_na_rep():
    df = pd.DataFrame({"A": [1.0, float("nan")], "B": [None, 2.0],
                       "C": [pd.NA, "text"]})
    out = to_latex(df, full=False)
    assert "nan" not in out and "None" not in out
    assert re.search(r"1\.000 &\s*&\s*\\\\", out)  # two blank cells
    assert re.search(r"&\s*2\.000 & text", out)

    dashed = to_latex(df, na_rep="--", full=False)
    assert "1.000 & -- & --" in dashed
    assert "-- & 2.000 & text" in dashed


def test_index_missing_labels_use_na_rep():
    df = pd.DataFrame({"A": [1.0, 2.0]}, index=["a", None])
    out = to_latex(df, index=True, full=False)
    assert "None" not in out
    assert re.search(r"&\s*2\.000", out)  # blank index label cell

    dashed = to_latex(df, index=True, na_rep="n/a", full=False)
    assert "n/a & 2.000" in dashed


def test_regression_table():
    import numpy as np
    import statsmodels.formula.api as smf

    rng = np.random.default_rng(0)
    x = rng.normal(size=100)
    y = 0.5 * x + rng.normal(size=100)
    
    df = pd.DataFrame({"y": y, "x": x})
    m = smf.ols("y ~ x", data=df).fit()
    
    from lattab import regression_table

    tex = regression_table([m], caption="R", label="tab:r",
                           style="hline-hline")
    assert "x" in tex and "Intercept" in tex
    assert re.search(r"\d\.\d{3}\*", tex)          # stars
    assert "(0." in tex                            # SEs in parentheses
    assert "Observations & 100" in tex
    assert tex.count(r"\hline\hline") >= 2
