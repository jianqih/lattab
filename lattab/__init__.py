"""lattab: convert DataFrames and regression results to LaTeX tables.

Quick start::

    from lattab import to_latex, regression_table

    to_latex(df, caption="Summary statistics", label="tab:summary",
             style="hline-hline")

    regression_table([m1, m2], caption="Main results", label="tab:reg",
                     style="double-outer")
"""

from .core import escape, to_latex
from .estimation import FittedRegression, fit_regression
from .regression import regression_table
from .samples import fit_regressions
from .styles import (
    BOOKTABS,
    DOUBLE_OUTER,
    GRID,
    HHLINE,
    SINGLE,
    RuleStyle,
    get_style,
)

__all__ = [
    "to_latex",
    "fit_regression",
    "fit_regressions",
    "FittedRegression",
    "regression_table",
    "escape",
    "RuleStyle",
    "get_style",
    "BOOKTABS",
    "DOUBLE_OUTER",
    "HHLINE",
    "SINGLE",
    "GRID",
]

__version__ = "0.1.0"
