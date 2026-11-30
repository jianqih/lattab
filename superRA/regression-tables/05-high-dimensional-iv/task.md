---
title: "Absorb high-dimensional fixed effects in IV"
status: approved
depends_on: []
---

## Objective

Support 2SLS with multiple high-cardinality fixed effects without constructing a dense matrix of indicators.

## Details

On a small panel, compare coefficients, clustered standard errors and first-stage diagnostics to explicit indicator 2SLS using identical covariance conventions. Run a larger panel with many effect levels and record its size and peak memory.

## Results

Pass `absorb_iv=True` to [fit_regression](../../../lattab/estimation.py) to jointly residualize the outcome, controls, endogenous variables and excluded instruments before 2SLS. The within result estimates slopes and retains singleton observations. The table reports full and within R-squared separately. The included-instrument regression uses the original-scale first-stage R-squared and the excluded-instrument test uses the fitted covariance. Homoskedastic first stages with one or two varying effects use the exact absorbed rank for F-test denominator degrees of freedom. With three or more varying effects they report the asymptotic chi-square Wald test.

[Small-panel tests](../../../tests/test_absorbed_iv.py) compared slope estimates, full slope covariance, R-squared and first-stage diagnostics with explicitly coded indicators under robust, homoskedastic and two-way clustered covariance. The [fresh-process benchmark](attachments/benchmark.py) fit 120,000 observations, 10,000 firm effects and 12 period effects. The estimated slope was 1.503402 and peak process RSS was 502.1 MiB in the measurement run. RSS includes Python, imported packages, generated data, estimation and first-stage diagnostics.

## Review Notes

Independent review compared first-stage statistics for two endogenous variables without exogenous controls across nested, disconnected and singleton-containing panels. The largest diagnostic difference was 1.14e-13.

## Reproduction

```yaml
steps:
  - name: benchmark-absorbed-iv
    kind: check
    cmd: PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 superRA/regression-tables/05-high-dimensional-iv/attachments/benchmark.py
    deps:
      - superRA/regression-tables/05-high-dimensional-iv/attachments/benchmark.py
      - lattab/estimation.py
      - pyproject.toml
```
