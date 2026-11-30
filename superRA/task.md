---
title: "LaTeX tables for DataFrames and regressions"
status: approved
depends_on: []
---

## Objective

Document how `lattab` fits OLS and IV models and exports DataFrames and regression comparisons to LaTeX. Tie the reported coefficients, inference and formatting to executable tests. [Public API](../lattab/__init__.py) · [Usage examples](../README.md)

## Details

The original OLS example draws 100 observations with NumPy seed 0. The statsmodels regression comparisons use 96 observations in 12 groups with seed 37. The cross-database tests also estimate models on Card, Mroz and Grunfeld data, read from separate local SQLite files. The datasets ship with the test dependencies. The two-model LaTeX compilation test runs when `pdflatex` is on the path. [Original example](../tests/test_lattab.py#L53) · [Regression fixtures](../tests/test_regression_tables.py#L17) · [Three-database example](../examples/multiple_databases.py) · [Package dependencies](../pyproject.toml)

## Results

All 43 cases passed on Python 3.12.7 with linearmodels 7.1 and statsmodels 0.15.0. The suite includes the original 21 cases, 19 econometrics and cross-database cases, and three additional rule-style cases. It checks model-specific samples, first-stage diagnostics, fixed effects, covariance estimates and the saved five-column LaTeX table. [Registered check](#step-test-lattab) · [Cross-database tests](../tests/test_econometrics.py) · [Input hashes](../repro-lock.json)

Three tests cover formatting used by both exporters.

| Test | What it checks |
| --- | --- |
| [Style lookup](../tests/test_lattab.py#L9) | The default resolves to `hline-hline`, the `booktabs` name resolves to its preset, and supplied preset and custom styles retain the sampled rules. |
| [Plain text](../tests/test_lattab.py#L17) | `escape` quotes percent signs, underscores, and dollar signs in the three examples. |
| [Text mixed with math](../tests/test_lattab.py#L23) | `escape_mixed` preserves an inline delta expression and escapes underscores in surrounding or plain text. |

The DataFrame tests cover tabular formatting, metadata, and renamed headers. The regression tests compare the exported cells with fitted results and compile an OLS–WLS comparison. [DataFrame tables](dataframe-tables/task.md) · [Regression tables](regression-tables/task.md)

## Reproduction

```yaml
steps:
  - name: test-lattab
    kind: check
    cmd: PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 pytest -q -ra -p no:cacheprovider tests/test_lattab.py tests/test_regression_tables.py tests/test_econometrics.py
    deps:
      - tests/test_lattab.py
      - tests/test_regression_tables.py
      - tests/test_econometrics.py
      - examples/multiple_databases.py
      - examples/multiple_databases.tex
      - lattab/__init__.py
      - lattab/core.py
      - lattab/styles.py
      - lattab/regression.py
      - lattab/estimation.py
      - pyproject.toml
```
