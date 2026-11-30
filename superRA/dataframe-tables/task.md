---
title: "DataFrame tables"
status: approved
---

## Objective

Record how `to_latex` renders a numeric DataFrame, table metadata, and a renamed math header in the cases exercised by the suite. [Exporter](../../lattab/core.py#L61)

## Results

All three DataFrame cases passed in the [clean-checkout test run](../task.md#step-test-lattab).

| Test | What it checks |
| --- | --- |
| [Default tabular](../../tests/test_lattab.py#L31) | With `full=False`, the returned string contains three double horizontal rules and the formatted row `1.000 & 0.123`. |
| [Full table with booktabs](../../tests/test_lattab.py#L38) | The output contains the top and bottom booktabs rules, the supplied caption and label, and the note text. |
| [Renamed header](../../tests/test_lattab.py#L47) | The replacement header retains its inline LaTeX math delimiters and delta command. |
