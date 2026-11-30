---
title: "LaTeX tables for DataFrames and regressions"
status: approved
depends_on: []
---

## Objective

Document how `lattab` exports DataFrames and fitted models to LaTeX. Identify the shared formatting rules and tie each claim about test coverage to an assertion in the existing suite. [Public API](../lattab/__init__.py) · [Usage examples](../README.md)

## Details

The suite uses in-memory DataFrames and generates the OLS sample with NumPy seed 0. Its file inputs are the test module, the imported package modules, and the package metadata. The test environment requires pandas, NumPy, statsmodels, and pytest. [Test fixtures](../tests/test_lattab.py#L31) · [Package dependencies](../pyproject.toml#L10)

## Results

All seven tests passed in a clean checkout of commit `fafc2f7` with Python 3.12.6, pytest 9.1.1, pandas 2.3.1, NumPy 2.0.2, and statsmodels 0.14.6. superRA reran the suite from the six listed inputs and reported the check fresh. A second run in the project checkout produced an identical verification record. [Registered check](#step-test-lattab) · [Input hashes](../repro-lock.json)

Three tests cover formatting used by both exporters.

| Test | What it checks |
| --- | --- |
| [Style lookup](../tests/test_lattab.py#L9) | The default resolves to `hline-hline`, the `booktabs` name resolves to its preset, and supplied preset and custom styles retain the sampled rules. |
| [Plain text](../tests/test_lattab.py#L17) | `escape` quotes percent signs, underscores, and dollar signs in the three examples. |
| [Text mixed with math](../tests/test_lattab.py#L23) | `escape_mixed` preserves an inline delta expression and escapes underscores in surrounding or plain text. |

The exporter-specific assertions are recorded under [DataFrame tables](dataframe-tables/task.md) and [regression tables](regression-tables/task.md). The suite inspects LaTeX strings. Compiling a document falls outside its coverage.

## Reproduction

```yaml
steps:
  - name: test-lattab
    kind: check
    cmd: PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 pytest -q -p no:cacheprovider tests/test_lattab.py
    deps:
      - tests/test_lattab.py
      - lattab/__init__.py
      - lattab/core.py
      - lattab/styles.py
      - lattab/regression.py
      - pyproject.toml
```
