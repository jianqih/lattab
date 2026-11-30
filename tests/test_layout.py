"""Publication-layout options: siunitx alignment, resizing, long tables."""

import re
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from lattab import fit_regression, regression_table


@pytest.fixture(scope="module")
def fits():
    rng = np.random.default_rng(37)
    data = pd.DataFrame({
        "y": rng.normal(size=96), "x": rng.normal(size=96),
        "z": rng.normal(size=96), "g": rng.integers(0, 12, size=96),
    })
    return {
        "OLS": smf.ols("y ~ x + z", data=data).fit(),
        "WLS": smf.wls("y ~ x", data=data, weights=1 + data["g"] / 12).fit(),
    }


def test_siunitx_column_spec_and_cells(fits):
    tex = regression_table([fits["OLS"]], siunitx=True, full=False)
    assert tex.splitlines()[0] == r"% Requires: \usepackage{siunitx}"
    # 96 observations and coefficients below ten size the column format.
    assert r"S[table-format=-2.3," in tex
    assert " input-symbols={(,)}" in tex
    assert " table-space-text-post=3em]" in tex
    assert " & {y} \\\\" in tex  # header cell braced as text
    assert not any("{{" in line for line in tex.splitlines()[2:])  # no double bracing


def test_siunitx_stars_ride_in_braces(fits):
    tex = regression_table([fits["OLS"], fits["WLS"]], siunitx=True, full=False)
    # A coefficient prints as number{stars}, never a plain trailing run.
    assert re.search(r"\d\.\d{3}\{\*+\}", tex)
    assert not re.search(r"\d\.\d{3}\*+ &", tex)
    # Standard errors stay unwrapped so siunitx aligns them by decimal point.
    se_lines = [line for line in tex.splitlines()
                if line.strip().startswith("& (0.") or line.strip().startswith("& (-0.")]
    assert se_lines


def test_siunitx_braces_text_cells(fits):
    rng = np.random.default_rng(5)
    data = pd.DataFrame({
        "y": rng.normal(size=96), "x": rng.normal(size=96),
        "g": np.tile(range(12), 8),
    })
    fit = fit_regression(data, "y", "x", fixed_effects="g")
    tex = regression_table(
        [fit], siunitx=True, fe_style="checkmark",
        extra_rows={"Sample": ["HC3"]}, full=False,
    )
    assert r"{$\checkmark$}" in tex
    assert r"{HC3}" in tex
    assert re.search(r"Observations & 96 \\\\", tex)  # plain numbers stay bare


def test_siunitx_confidence_intervals_are_braced(fits):
    tex = regression_table([fits["OLS"]], siunitx=True, inference="ci", full=False)
    import re
    assert re.search(r"\{\[-?\d\.\d{3}, -?\d\.\d{3}\]\}", tex)


def test_resize_wraps_tabular(fits):
    tex = regression_table([fits["OLS"], fits["WLS"]], resize=True)
    body = tex.splitlines()
    assert any(line.strip().startswith(r"\resizebox{\linewidth}{!}{%") for line in body)
    assert any(line.strip() == "}" for line in body)
    assert r"\end{table}" in tex


def test_longtable_repeats_header_and_ignores_float(fits):
    tex = regression_table(
        [fits["OLS"], fits["WLS"]], longtable=True,
        caption="Long", label="tab:long", notes="note",
    )
    lines = tex.splitlines()
    assert lines[0] == r"% Requires: \usepackage{longtable}"
    assert lines[1] == r"\begin{longtable}{lcc}"
    assert r"\caption{Long}\label{tab:long} \\" in tex
    assert tex.count(r"\endfirsthead") == 1 and tex.count(r"\endhead") == 1
    # the dependent-variable header repeats on every page break
    assert tex.count(" & y \\\\") == 2
    assert r"\end{longtable}" in tex
    assert r"\begin{table}" not in tex and r"emph{Notes}: note" in tex


def test_longtable_rejects_resize(fits):
    with pytest.raises(ValueError, match="longtable cannot be wrapped"):
        regression_table([fits["OLS"]], longtable=True, resize=True)


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex is unavailable")
@pytest.mark.parametrize("options", [
    {"siunitx": True},
    {"siunitx": True, "inference": "ci"},
    {"longtable": True, "caption": "Long", "label": "tab:l"},
    {"resize": True},
])
def test_layouts_compile(fits, tmp_path, options):
    tex = regression_table([fits["OLS"], fits["WLS"]],
                           model_names=["OLS", "WLS"], **options)
    preamble = (
        "\\documentclass{article}\n"
        "\\usepackage{siunitx}\n"
        "\\usepackage{longtable}\n"
        "\\usepackage{graphicx}\n"
        "\\begin{document}\n"
    )
    source = tmp_path / "table.tex"
    source.write_text(preamble + tex + "\n\\end{document}\n", encoding="utf-8")
    run = subprocess.run(
        ["pdflatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode",
         source.name],
        cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, timeout=30,
    )
    assert run.returncode == 0, run.stdout
    assert (tmp_path / "table.pdf").stat().st_size > 0
