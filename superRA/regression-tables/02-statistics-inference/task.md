---
title: "Customize summary statistics and inference"
status: approved
depends_on: []
---

## Objective

Let authors select summary rows, order, labels and precision, and choose standard errors or 95% confidence intervals below coefficients.

## Details

Render and compile both inference formats from the same five fits. Compare printed intervals to fitted results, distinguish within and inclusive R-squared, and leave unavailable statistics blank. Combine the options with grouped headings in the [paper table](../../../examples/multiple_databases.tex) without hand-editing LaTeX.

## Results

The [five-model test](../../../tests/test_econometrics.py) compiled the grouped Card, Mroz and Grunfeld table with standard errors and with 95% intervals. Printed bounds matched the native fits. Cluster counts and within R-squared appeared for the absorbed Grunfeld fit, with blank cells for unavailable values. The [MNLogit tests](../../../tests/test_regression_tables.py) also checked the bounds for each outcome with labeled and array inputs. All 49 cases passed in the [registered suite](../../task.md#step-test-lattab). [Usage](../../../README.md)

## Review Notes

Independent review checked the five-column intervals and compared post-fit HC3 intervals for labeled and array designs to six decimal places.
