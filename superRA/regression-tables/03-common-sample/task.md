---
title: "Compare specifications on a common sample"
status: approved
depends_on: []
---

## Objective

Offer an opt-in common estimation sample for specifications fitted to the same dataset. Intersect eligible observations before refitting each model.

## Details

Construct two specifications with equal counts but different missing rows, including a missing cluster identifier. Verify the retained observation identities and estimates against fits on the manually intersected sample. Preserve per-model samples by default.

## Results

In the [common-sample check](../../../tests/test_common_sample.py), two specifications used 89 observations apiece before intersection and the same 88 observations after intersection. Coefficients and indexed residuals agreed with manual fits on those rows, including when original index labels repeated. [Public interface](../../../lattab/samples.py) · [Registered suite](../../task.md#step-test-lattab)

## Review Notes

Independent review verified the observation identities and estimates against the manual intersection.
