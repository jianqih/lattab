# lattab

Convert DataFrames and regression results to LaTeX tables in multiple formats.

Self-contained Python package (runtime dependency: `pandas` only; statsmodels
is optional and needed for regression tables).

## Installation

```bash
pip install -e ~/Dropbox/Codes/lattab   # editable install
```

## Styles

| name | rules |
|---|---|
| `"hline-hline"` (default) | `\hline\hline` everywhere (AER-style templates) |
| `"booktabs"` | `\toprule` / `\midrule` / `\bottomrule` |
| `"hline"` | single `\hline` |
| custom | pass your own `RuleStyle(name, top, mid, bottom)` |

## Usage

```python
from lattab import to_latex, regression_table

# DataFrame -> table
to_latex(df, caption="Summary statistics", label="tab:sum",
         style="booktabs", digits=3, rename={"old": "New"})

# Regression results -> table
tex = regression_table(
    [m1, m2],                      # statsmodels results objects
    model_names=[r"$\Delta$ UR", "Model 2"],
    caption="Main results",
    label="tab:reg",
    style="hline-hline",
    rename={"d_fedfunds": r"$\Delta$ FFR"},
    notes=r"Standard errors in parentheses. *** $p<0.01$.",
)
```

Inline math in labels, headers, and notes is preserved automatically: text
inside `$...$` spans is passed through verbatim, everything else is escaped.

## Tests

```bash
cd ~/Dropbox/Codes/lattab && python -m pytest tests/
```
