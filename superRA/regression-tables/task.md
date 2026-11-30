---
title: "Regression tables"
status: approved
---

## Objective

Record what the single-model test establishes about `regression_table`, including how much of the documented significance-star convention it checks. [Exporter and options](../../lattab/regression.py#L25)

## Results

The single-model case passed in the [clean-checkout test run](../task.md#step-test-lattab). It fits a statsmodels OLS regression on 100 observations generated with a fixed seed. It checks for `x` and `Intercept`, a number printed to three decimal places followed by a star, the substring `(0.` from a standard error, the row text `Observations & 100`, and at least two double horizontal rules. [OLS test and assertions](../../tests/test_lattab.py#L53)

The star assertion accepts any positive number of stars. With the default cutoffs, the formatter assigns `***` to every p-value below 0.10, including 0.08. The documented convention assigns one star at 0.08 and two at 0.03. Exact cutoff behavior and multi-model tables fall outside the test. [Star assertion](../../tests/test_lattab.py#L69) · [Cutoff logic](../../lattab/regression.py#L13) · [Documented convention](../../lattab/regression.py#L57)
