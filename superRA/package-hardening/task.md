---
title: "Package hardening: missing values, CI, metadata, publication layouts, model coverage"
status: approved
depends_on: [regression-tables]
---

## Objective

Harden the released package along five axes identified in review: render missing
values honestly, protect the suite with continuous integration, complete the
packaging metadata with a license, add publication-grade layout options, and
cover the remaining standard econometric result types. [Exporter](../../lattab/core.py) · [Regression renderer](../../lattab/regression.py) · [Workflow](../../.github/workflows/tests.yml)

## Details

`to_latex` maps NaN, None and pd.NA cells (and missing index labels) to a
configurable `na_rep`, blank by default, and drops the "None" header an unnamed
index used to print; its row loop now uses `itertuples` with an `iterrows`
fallback for duplicated columns. GitHub Actions runs the registered pytest
command on Python 3.9 through 3.13. The package gained an MIT LICENSE, complete
pyproject metadata (authors, classifiers, URLs) and a single-source version via
`[tool.hatch.version]`. `regression_table` adds `siunitx=True` (S columns sized
to the displayed numbers, stars in braces, text cells braced), `resize=True`
(resizebox to line width) and `longtable=True` (repeating headers, caption
inside, floats ignored); `marginal_effects=True` now accepts Probit, and GLM
columns name their family in the estimator row with unavailable statistics
blank. [Missing values](../../lattab/core.py) · [Layout options](../../lattab/regression.py) · [Model coverage](../../tests/test_model_coverage.py)

## Results

The registered test-lattab step passed with 77 cases after the changes, covering
the five axes above; the compile-guide step rebuilt the README PDF including
the new publication-layout guide; benchmark-absorbed-iv reran unchanged at
120,000 rows with slope 1.503402. The benchmark's registered command now pins
the framework Python 3.12 interpreter because the `superra` CLI's uv wrapper
shadows `python3` with its own dependency-free ephemeral interpreter.
[Registered checks](../task.md#reproduction) · [Input hashes](../../repro-lock.json)
