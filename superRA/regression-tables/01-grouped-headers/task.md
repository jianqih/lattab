---
title: "Group model columns and summarize controls"
status: approved
depends_on: []
---

## Objective

Group columns by dataset or fitted model. Let authors display a labeled indicator row for each declared set of controls.

## Details

Compile the [five-column example](../../../examples/multiple_databases.py) with Card spanning three columns and Mroz and Grunfeld one each. Verify the FE indicators and the control-group cells against each specification. In an MNLogit table, show the model name once above its outcome comparisons.

## Results

The [compiled guide](../../../README.pdf) groups the five specifications under Card, Mroz and Grunfeld. Experience controls are checked in the four wage columns. MNLogit headings span the fitted outcome comparisons. Partial control sets print “Partial”. [Five-column source](../../../examples/multiple_databases.tex) · [Column and control tests](../../../tests/test_regression_tables.py)

The [registered suite](../../task.md#step-test-lattab) ran all 46 cases successfully against the bundled data and the saved example.

## Review Notes

Independent review verified header widths, partial control groups and LaTeX compilation.

## Reproduction

```yaml
steps:
  - name: compile-guide
    kind: build
    cmd: 'outdir=$(mktemp -d) && latexmk -pdf -halt-on-error -interaction=batchmode -outdir="$outdir" README.tex && cp "$outdir/README.pdf" README.pdf'
    deps:
      - README.tex
      - examples/multiple_databases.tex
    outs:
      - README.pdf
```
