# lattab

Fit OLS and instrumental-variable regressions with fixed effects, and export
DataFrames or fitted models to LaTeX.

[User guide (PDF)](README.pdf) · [LaTeX source](README.tex)

The base package requires pandas. Model fitting uses the optional
`econometrics` extra. The table exporter also accepts fitted statsmodels and
linearmodels results directly.

Tested result types include OLS, WLS, GLS, binary Logit, IV2SLS and PanelOLS.
The exporter expects one coefficient per term. Multi-equation results such as
MNLogit require a separate presentation for each outcome. Custom rows accept
plain text such as `R&D` and inline LaTeX math between dollar signs.

## Installation

```bash
python -m pip install -e .                 # table exporters
python -m pip install -e ".[econometrics]" # include regression fitting
```

## Styles

For general-purpose regression tables, use `style="double-outer"`.
Both exporters accept the same styles. The default is `"hline-hline"`.

| name | rules |
|---|---|
| `"double-outer"` | `\hline\hline` at the top and bottom; single `\hline` inside |
| `"hline-hline"` (default) | `\hline\hline` at every separator |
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
    style="double-outer",
    rename={"d_fedfunds": r"$\Delta$ FFR"},
    notes=r"Standard errors in parentheses. *** $p<0.01$.",
)
```

Inline math in labels, headers, and notes is preserved automatically: text
inside `$...$` spans is passed through verbatim, everything else is escaped.

## Compare OLS, IV and fixed effects

This example estimates three specifications on the same Card wage observations.
The two IV columns instrument years of schooling with proximity to a four-year
college. The last column adds separate effects for metropolitan and Southern
residence in 1966.

```python
from linearmodels.datasets import card
from lattab import fit_regression, regression_table

wages = card.load()
controls = ["exper", "expersq"]
iv = dict(endogenous="educ", instruments="nearc4")
ols = fit_regression(wages, "lwage", ["educ", *controls])
tsls = fit_regression(wages, "lwage", controls, **iv)
tsls_fe = fit_regression(wages, "lwage", controls, fixed_effects=["smsa66", "south66"], **iv)

tex = regression_table(
    [ols, tsls, tsls_fe], model_names=["OLS", "IV", "IV with FE"],
    keep=["educ"], rename={"educ": "Schooling"}, show_first_stage=True,
)
```

Each fit uses observations complete for its own specification, including its
cluster variables. The default is HC0. Pass `clusters="firm"` or
`clusters=["firm", "year"]` for one- or two-way clustering. OLS absorbs the
fixed effects. IV includes indicators in both stages, so IV memory use grows
with the number of categories. The native result, including IV first-stage
regressions, is available as `tsls.result`.

Detailed tables label the outcome and estimator rows `Dep. var.` and `Est.`.
Override them with `rename={"Dependent variable": "Outcome", "Estimator": "Method"}`.
Use `rename={"Observations": "Obs.", "$R^2$": "R-sq."}` for regression
summary rows. For a DataFrame summary, use
`to_latex(df.describe(), index=True, rename={"count": "Obs."})`.

Tables align coefficients by name and leave absent estimates blank. The fixed
effect rows name each dimension. Use `fe_style="checkmark"` for a tick on
included effects and a blank elsewhere, or `fe_style="yes_no"` for the default
text labels. The checkmark requires `\usepackage{amssymb}` in the paper preamble. `show_first_stage=True` adds the partial
R-squared and joint test of the excluded instruments for each endogenous
variable. The table prints the fitted test's reference distribution, including
the robust Wald chi-square. [First-stage diagnostics](https://bashtage.github.io/linearmodels/iv/iv/linearmodels.iv.results.FirstStageResults.diagnostics.html)

The model R-squared includes fixed effects. In the Card IV column it is
negative because the structural residual sum of squares exceeds the centered
total sum of squares.

## Reproduce the five-column table

The example creates three separate temporary SQLite databases from datasets
included with the Python packages, reads each sample with SQL, and fits the
five columns below. It runs offline after installation. The wage models include
experience and its square. The Grunfeld columns of the source data measure
investment, firm value and capital at 1947 prices.

| Database | Specifications | Estimation sample |
| --- | --- | ---: |
| Card | OLS, IV, IV with two location effects | 3,010 per column |
| Mroz | IV with mother's and father's schooling as excluded instruments | 428 observed log wages among 753 records |
| Grunfeld | Firm and year effects, standard errors clustered by firm | 220 firm-years, 11 firms |

```bash
python -m examples.multiple_databases > comparison.tex
```

The column and fixed-effect layout follows Julia's RegressionTables.jl.
[Example script](examples/multiple_databases.py) · [Generated LaTeX table](examples/multiple_databases.tex) · [Dataset examples](https://bashtage.github.io/linearmodels/iv/examples/basic-examples.html) · [Grunfeld data](https://www.statsmodels.org/stable/datasets/generated/grunfeld.html) · [RegressionTables.jl](https://github.com/jmboehm/RegressionTables.jl)

## Tests

```bash
python -m pip install -e ".[test]"
python -m pytest tests/
```
