# lattab

Convert DataFrames and regression results to LaTeX tables in multiple formats.
The base package requires `pandas`. Install `.[econometrics]` to fit OLS,
IV and multi-way fixed effects. The package is importable via
`sys.path.insert(0, <repo root>)` or `pip install -e .`.

The project guide includes a five-model comparison estimated from three
SQLite databases. [Examples and installation](../README.md)

## Styles

| name | rules |
|---|---|
| `"double-outer"` (recommended for regression tables) | `\hline\hline` at the top and bottom; single `\hline` inside |
| `"hline-hline"` (default) | `\hline\hline` at every separator |
| `"booktabs"` | `\toprule` / `\midrule` / `\bottomrule` |
| `"hline"` | single `\hline` |
| `"grid"` | single `\hline` (extend by passing a custom `RuleStyle`) |

## Usage

```python
from lattab import to_latex, regression_table

# DataFrame -> table
to_latex(df, caption="Summary statistics", label="tab:sum",
         style="booktabs", digits=3, rename={"old": "New"})

# Regression results -> table
from lattab import regression_table
tex = regression_table(
    [m1, m2],                      # statsmodels results objects
    model_names=[r"$\Delta$ UR", "Model 2"],
    caption="Main results",
    label="tab:reg",
    style="double-outer",
    rename={"d_fedfunds": r"$\Delta$ FFR"},
    notes=r"Standard errors in parentheses. *** $p<0.01$.",
)
```

Inline math in labels, headers, and notes is preserved automatically: text
inside `$...$` spans is passed through verbatim, everything else is escaped.

## Tests

```bash
python -m pytest tests/
```
