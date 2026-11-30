---
title: "Regression tables"
status: approved
depends_on: []
---

## Objective

Verify that `regression_table` reports the coefficients, standard errors, significance levels, observation counts, and R-squared values supplied by fitted statsmodels models. Cover formula and NumPy inputs, alternative covariance estimators, weighted least squares, and side-by-side specifications. Correct confirmed export errors and check that a two-model table compiles in LaTeX. [Exporter](../../lattab/regression.py)

Estimate OLS, IV and fixed-effect specifications on separate SQLite databases. Compare estimates and covariance matrices using independent calculations, then align the estimates, instrument sets and fixed effects in one table. [Fitting interface](../../lattab/estimation.py) · [Example](../../examples/multiple_databases.py)

## Results

All five research-table extensions passed independent review. [Grouped headers](01-grouped-headers/task.md) · [Summary statistics and inference](02-statistics-inference/task.md) · [Common samples](03-common-sample/task.md) · [Average marginal effects](04-average-marginal-effects/task.md) · [Absorbed IV](05-high-dimensional-iv/task.md)

All 14 additional cases and the original OLS example passed. Nine fitted-model cases compare every printed coefficient, standard error, and R-squared value with statsmodels at five decimal places. They also check term names, star counts, and the number of observations. [Model fits](../../tests/test_regression_tables.py#L28) · [Cell comparisons](../../tests/test_regression_tables.py#L69) · [Original OLS test](../../tests/test_lattab.py#L53) · [Registered run](../task.md#step-test-lattab)

| Case | What the checks establish |
| --- | --- |
| Conventional OLS, HC3, and clustered standard errors | Each table uses the covariance estimate and p-values of its own fitted result. Both fit-time and post-fit HC3 retain the coefficient names. [Numeric checks](../../tests/test_regression_tables.py#L69) |
| WLS, GLS, fixed effects with an interaction, no intercept, and NumPy OLS | Rows match the estimated terms and their values, including the names attached to an unlabeled NumPy result by statsmodels. [Model fits](../../tests/test_regression_tables.py#L28) |
| Two specifications with different controls and estimation samples | A term absent from one model leaves a blank cell in that column. The table aligns the estimates, standard errors, 96 and 92 observations, and both R-squared values under their headings. A full OLS–WLS table compiles to PDF. [Column comparison](../../tests/test_regression_tables.py#L87) · [LaTeX compilation](../../tests/test_regression_tables.py#L147) |
| Default and custom star cutoffs | Each cutoff strictly above the p-value contributes one star. Under the defaults, 0.08, 0.03, and 0.005 print one, two, and three stars respectively. Exact boundary values are tested. [Cutoff cases](../../tests/test_regression_tables.py#L107) |
| Results with numeric labels and no model metadata | The exporter matches reordered standard errors and p-values to their coefficient labels and supplies a default model heading. [Labeled statistics](../../tests/test_regression_tables.py#L125) |

The three-database example fits five models. Card contributes 3,010 observations in each of three specifications. Mroz contributes 428 observed log wages. Grunfeld contributes 220 firm-years across 11 firms. Independent tests compare OLS against statsmodels HC0, 2SLS against an explicit instrument projection and structural-residual sandwich, and absorbed firm and year effects against a dummy-variable regression clustered by firm. Further checks cover nested effects, multiple endogenous regressors, two-way clustering and the first-stage reference distributions. The saved table must match the generated LaTeX byte for byte. [Numerical tests](../../tests/test_econometrics.py) · [Generated table](../../examples/multiple_databases.tex)
