---
title: "LaTeX tables for DataFrames and regressions"
status: approved
depends_on: []
---

## Objective

Document how `lattab` exports DataFrames and fitted models to LaTeX. Identify the shared formatting rules and tie each claim about test coverage to an assertion in the existing suite. [Public API](../lattab/__init__.py) · [Usage examples](../README.md)

## Details

The original OLS example draws 100 observations with NumPy seed 0. The regression comparisons use 96 observations in 12 groups with seed 37. Both samples are generated in memory. The numerical checks use the package’s test dependencies. The two-model LaTeX compilation test runs when `pdflatex` is on the path. [Original example](../tests/test_lattab.py#L53) · [Regression fixtures](../tests/test_regression_tables.py#L17) · [Package dependencies](../pyproject.toml#L10)

## Results

The registered suite ran all 21 cases on Python 3.12.6 with statsmodels 0.14.6. Every case passed, including the two-model PDF compilation. [Registered check](#step-test-lattab) · [Input hashes](../repro-lock.json)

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
    cmd: PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 pytest -q -ra -p no:cacheprovider tests/test_lattab.py tests/test_regression_tables.py
    deps:
      - tests/test_lattab.py
      - tests/test_regression_tables.py
      - lattab/__init__.py
      - lattab/core.py
      - lattab/styles.py
      - lattab/regression.py
      - pyproject.toml
```
