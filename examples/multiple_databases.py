"""Run five specifications from three local SQLite databases and print LaTeX.

From the repository root, run `python -m examples.multiple_databases`.
The source datasets ship with linearmodels and statsmodels.
"""

from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from linearmodels.datasets import card, mroz
import pandas as pd
from statsmodels.datasets import grunfeld

from lattab import fit_regression, regression_table


def _read_database(path, observations, query):
    with closing(sqlite3.connect(path)) as db:
        observations.to_sql("observations", db, index=False)
        return pd.read_sql_query(query, db)


def example_models(directory: Path):
    """Create three databases in an empty directory and fit each sample."""
    card_data = _read_database(
        directory / "card.sqlite", card.load(),
        "SELECT lwage, educ, exper, expersq, nearc4, smsa66, south66 FROM observations",
    )
    mroz_data = _read_database(
        directory / "mroz.sqlite", mroz.load(),
        "SELECT lwage, educ, exper, expersq, motheduc, fatheduc FROM observations "
        "WHERE lwage IS NOT NULL",
    )
    panel = _read_database(
        directory / "grunfeld.sqlite", grunfeld.load_pandas().data,
        "SELECT invest, value, capital, firm, year FROM observations",
    )

    experience = ["exper", "expersq"]
    card_iv = dict(endogenous="educ", instruments="nearc4")
    models = [
        fit_regression(card_data, "lwage", ["educ", *experience]),
        fit_regression(card_data, "lwage", experience, **card_iv),
        fit_regression(card_data, "lwage", experience, **card_iv, fixed_effects=["smsa66", "south66"]),
        fit_regression(mroz_data, "lwage", experience, endogenous="educ", instruments=["motheduc", "fatheduc"]),
        fit_regression(panel, "invest", ["value", "capital"], fixed_effects=["firm", "year"], clusters="firm"),
    ]
    return models, ["(1)", "(2)", "(3)", "(4)", "(5)"]


def example_table(models, model_names, *, inference="se", summary_stats=None, stat_digits=None):
    return regression_table(
        models, model_names=model_names, style="booktabs", show_first_stage=True,
        inference=inference, summary_stats=summary_stats, stat_digits=stat_digits,
        column_groups=["Card", "Card", "Card", "Mroz", "Grunfeld"],
        control_groups={"Experience controls": ["exper", "expersq"]}, fe_style="checkmark",
        keep=["educ", "value", "capital"], digits=3,
        rename={
            "lwage": "Log wage", "invest": "Investment", "educ": "Schooling",
            "value": "Firm value", "capital": "Capital", "firm": "Firm", "year": "Year",
            "Observations": "Obs.", "smsa66": "Metro (1966)", "south66": "South (1966)",
        },
        caption="Wage and investment regressions across three databases", label="tab:databases",
        notes=(
            "The wage regressions control for experience and its square. "
            "In Card, nearc4 indicates residence near a four-year college in 1966. "
            "In Mroz, motheduc and fatheduc are parents' schooling. "
            "Grunfeld uses firm-clustered standard errors. "
            r"* $p<0.10$, ** $p<0.05$, *** $p<0.01$."
        ),
    )


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        print(example_table(*example_models(Path(directory))))
