---
title: "Report average marginal effects for Logit and MNLogit"
status: approved
depends_on: []
---

## Objective

Export average marginal effects and their uncertainty for binary and multinomial choice models. Label columns by predicted outcome.

## Details

Compare estimates and standard errors with statsmodels get_margeff(at="overall"). For three outcomes, include the reference category and verify each regressor’s three effects sum to zero within numerical tolerance.

## Results

Binary and multinomial fits on labeled and array inputs reproduced the native probability derivatives, standard errors, stars and intervals. Multinomial derivatives sum to zero across all three displayed outcomes to printed precision. Independent checks using a four-category fit verified the derivatives by differencing predicted probabilities and checked the confidence bounds to eight decimal places. [Tests](../../../tests/test_marginal_effects.py) · [Registered suite](../../task.md#step-test-lattab)

## Review Notes

Independent review checked mixed binary and multinomial output, derivatives, grouping and inference.
