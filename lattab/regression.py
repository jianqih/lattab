"""Render fitted regressions side by side in LaTeX."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import pandas as pd

from .core import escape, escape_mixed
from .estimation import FittedRegression
from .styles import RuleStyle, get_style


def _stars(p: float, thresholds: Sequence[float]) -> str:
    return "*" * sum(p < threshold for threshold in thresholds)


def _coefficient_statistics(result) -> pd.DataFrame:
    """Align labeled statistics by term and array statistics by position."""
    params = pd.Series(result.params)
    if not isinstance(result.params, (pd.Series, Mapping)):
        names = getattr(getattr(result, "model", None), "exog_names", None)
        if names is not None and len(names) == len(params):
            params.index = names
    se = result.bse if hasattr(result, "bse") else result.std_errors
    return pd.DataFrame(
        {"coef": params, "se": se, "pvalue": result.pvalues},
        index=params.index,
    ).rename(index=str)


def _label(name) -> str:
    """Escape a row label while keeping inline ``$...$`` math verbatim."""
    return escape_mixed(str(name))


@dataclass
class _Column:
    result: Any
    statistics: pd.DataFrame
    dependent: str
    estimator: str
    effects: tuple[str, ...] | None
    endogenous: tuple[str, ...]
    instruments: tuple[str, ...]
    clusters: tuple[tuple[str, int], ...]


def _column(fitted) -> _Column:
    if isinstance(fitted, FittedRegression):
        result = fitted.result
        return _Column(
            result, _coefficient_statistics(result).loc[list(fitted.terms)],
            fitted.dependent, "2SLS" if fitted.endogenous else "OLS",
            fitted.fixed_effects, fitted.endogenous, fitted.instruments,
            tuple(zip(fitted.clusters, fitted.cluster_counts)),
        )

    model = getattr(fitted, "model", None)
    dependent = getattr(model, "dependent", None)
    outcome_names = getattr(dependent, "cols", None) or getattr(dependent, "vars", [])
    outcome = getattr(model, "endog_names", None) or next(iter(outcome_names), "")
    estimator = type(model).__name__ if model is not None else ""
    if hasattr(fitted, "std_errors"):
        estimator = getattr(fitted, "method", None) or estimator
    effects = None
    if hasattr(fitted, "included_effects"):
        # PanelOLS names its dimensions Entity and Time. Use the data's index
        # names when available so they align with effects from fit_regression.
        dimensions = dict(zip(("Entity", "Time"), dependent.index.names))
        effects = tuple(dimensions.get(e) or e for e in fitted.included_effects)
    return _Column(
        fitted, _coefficient_statistics(fitted), outcome,
        "2SLS" if estimator == "IV-2SLS" else estimator, effects,
        tuple(getattr(getattr(model, "endog", None), "cols", ())),
        tuple(getattr(getattr(model, "instruments", None), "cols", ())), (),
    )


def regression_table(
    models: Sequence,
    model_names: Sequence[str] | None = None,
    caption: str | None = None,
    label: str | None = None,
    notes: str | None = None,
    style: str | RuleStyle | None = None,
    digits: int = 3,
    rename: Mapping[str, str] | None = None,
    stars: Sequence[float] = (0.1, 0.05, 0.01),
    show_const: bool = True,
    extra_rows: Mapping[str, Sequence[str]] | None = None,
    full: bool = True,
    position: str = "h!",
    *,
    keep: str | Sequence[str] | None = None,
    show_model_info: bool | None = None,
    show_first_stage: bool = False,
    fe_style: str = "yes_no",
) -> str:
    """Render one or more fitted models as a LaTeX regression table.

    Accepts ``fit_regression``, statsmodels and linearmodels results in any
    order. Coefficients align by name and absent estimates leave empty cells.

    Parameters
    ----------
    models : sequence
        Fitted model results, e.g. ``[m1, m2]``.
    model_names : sequence of str, optional
        Column headers. Detailed tables use numbered columns by default.
        Compact tables use the dependent variable name when available.
    style : str or RuleStyle, optional
        See :func:`lattab.core.to_latex`. Default ``"hline-hline"``.
    rename : mapping, optional
        Display names for coefficients, outcomes, instruments, effects and summary
        rows, e.g. ``{"Observations": "Obs.", "$R^2$": "R-sq."}``.
    stars : sequence of float
        Significance thresholds, ordered from largest to smallest
        (default ``(0.1, 0.05, 0.01)`` -> *, **, ***).
        Each cutoff strictly above the p-value contributes one star.
    show_const : bool
        Include the intercept row.
    extra_rows : mapping, optional
        Additional bottom rows. Cells escape plain text and preserve inline math, e.g. ``{"SE type": ["HC3", "HC3"]}``.
    keep : str or sequence of str, optional
        Display these coefficient names in the given order (before renaming).
    show_model_info : bool, optional
        Display outcome, estimator, known fixed effects, instruments and
        covariance. Defaults on for fits from lattab or linearmodels.
        Use the rename keys "Dependent variable" and "Estimator" to customize
        the default row labels "Dep. var." and "Est.".
    fe_style : {"yes_no", "checkmark"}
        Fixed-effect indicators. The checkmark style requires amssymb and
        leaves cells blank for absent or unreported effects.
    show_first_stage : bool
        Include the joint excluded-instrument statistic with its reference
        distribution and partial R-squared for each endogenous regressor.
    full, position, caption, label, notes
        See :func:`lattab.core.to_latex`.
    """
    if fe_style not in ("yes_no", "checkmark"):
        raise ValueError("fe_style must be yes_no or checkmark")
    included, absent = (r"$\checkmark$", "") if fe_style == "checkmark" else ("Yes", "No")
    rules = get_style(style)
    rename = rename or {}
    n_models = len(models)
    if not n_models:
        raise ValueError("models must contain at least one fitted result")
    columns = [_column(model) for model in models]
    if show_model_info is None:
        show_model_info = any(isinstance(m, FittedRegression) or hasattr(m, "std_errors") for m in models)
    if model_names is None:
        model_names = [
            f"({i})" if show_model_info else col.dependent or f"Model {i}"
            for i, col in enumerate(columns, 1)
        ]
    else:
        model_names = list(model_names)
    if len(model_names) != n_models:
        raise ValueError("model_names must contain one name per model")

    # Ordered coefficient list: union across models, intercept last.
    statistics = [col.statistics for col in columns]
    names = list(dict.fromkeys(name for frame in statistics for name in frame.index))
    const_names = {"Intercept", "const", "Constant"}
    if keep is None:
        terms = [k for k in names if k not in const_names] + [k for k in names if k in const_names]
    else:
        terms = [keep] if isinstance(keep, str) else list(keep)
        missing = [name for name in terms if name not in names]
        if missing:
            raise ValueError(f"unknown coefficient in keep: {', '.join(missing)}")

    def display(name: str) -> str:
        return _label(rename.get(name, name))

    def cell(frame, key, top: bool) -> str:
        if key not in frame.index:
            return ""
        if top:
            coef = float(frame.at[key, "coef"])
            p = float(frame.at[key, "pvalue"])
            return f"{coef:.{digits}f}{_stars(p, stars)}"
        se = float(frame.at[key, "se"])
        return f"({se:.{digits}f})"

    lines: list[str] = []
    lines.append(r"\begin{tabular}{l" + "c" * n_models + "}")
    lines.append(rules.top)
    lines.append(" & " + " & ".join(_label(name) for name in model_names) + r" \\")

    def table_row(label: str, values: Sequence[str]) -> None:
        lines.append(f"{_label(label)} & " + " & ".join(values) + r" \\")

    if show_model_info:
        table_row(rename.get("Dependent variable", "Dep. var."), [display(col.dependent) for col in columns])
        table_row(rename.get("Estimator", "Est."), [_label(col.estimator) for col in columns])
    lines.append(rules.mid)

    for key in terms:
        if show_const or key not in const_names:
            table_row(rename.get(key, key), [cell(frame, key, True) for frame in statistics])
            table_row("", [cell(frame, key, False) for frame in statistics])
    lines.append(rules.mid)

    if show_model_info:
        for effect in dict.fromkeys(e for col in columns for e in (col.effects or ())):
            table_row(f"{rename.get(effect, effect)} FE", [
                "" if col.effects is None else (included if effect in col.effects else absent)
                for col in columns
            ])
        if any(col.endogenous for col in columns):
            table_row("Endogenous", [", ".join(map(display, col.endogenous)) for col in columns])
            table_row("Excluded instruments", [", ".join(map(display, col.instruments)) for col in columns])
        # PanelResults stores the covariance label used in its summary as _cov_type.
        covariance = [getattr(c.result, "cov_type", getattr(c.result, "_cov_type", "")) for c in columns]
        if any(covariance):
            table_row("SE type", [_label(value) for value in covariance])
        if any(col.clusters for col in columns):
            table_row("Clusters (groups)", [
                ", ".join(f"{display(name)} ({count})" for name, count in col.clusters)
                for col in columns
            ])

    if show_first_stage:
        diagnostics = [col.result.first_stage.diagnostics if col.endogenous else None for col in columns]
        for term in dict.fromkeys(e for col in columns for e in col.endogenous):
            tests, partial = [], []
            for diag in diagnostics:
                if diag is None or term not in diag.index:
                    tests.append("")
                    partial.append("")
                    continue
                dist = diag.at[term, "f.dist"].replace("chi2", r"\chi^2")
                tests.append(f"${dist}={diag.at[term, 'f.stat']:.{digits}f}$")
                partial.append(f"{diag.at[term, 'partial.rsquared']:.{digits}f}")
            name = rename.get(term, term)
            table_row(f"First stage ({name})", tests)
            table_row(f"Partial $R^2$ ({name})", partial)

    def stat_row(label: str, values: Sequence) -> None:
        if any(pd.notna(value) for value in values):
            table_row(rename.get(label, label), [f"{value:.{digits}f}" if pd.notna(value) else "" for value in values])

    table_row(rename.get("Observations", "Observations"), [str(int(col.result.nobs)) for col in columns])
    # PanelOLS' default R-squared excludes the effects. Inclusive R-squared
    # uses the same full-model convention as an explicit dummy regression.
    stat_row("$R^2$", [getattr(c.result, "rsquared_inclusive", getattr(c.result, "rsquared", None)) for c in columns])
    stat_row("Pseudo $R^2$", [getattr(c.result, "prsquared", None) for c in columns])
    if extra_rows:
        for lab, vals in extra_rows.items():
            values = list(vals)
            if len(values) != n_models:
                raise ValueError(f"extra row {lab!r} must contain one cell per model")
            table_row(lab, [_label(value) for value in values])
    lines.append(rules.bottom)
    lines.append(r"\end{tabular}")

    body = "\n    ".join(lines)
    if not full:
        return body

    out = [f"\\begin{{table}}[{position}]", r"    \centering"]
    if caption:
        out.append(f"    \\caption{{{escape(caption)}}}")
    if label:
        out.append(f"    \\label{{{label}}}")
    out.append("    " + body)
    if notes:
        out.append(
            "    \\begin{flushleft}\n"
            "    \\footnotesize{\\emph{Notes}: " + escape_mixed(notes) + "}\n"
            "    \\end{flushleft}"
        )
    out.append("\\end{table}")
    return "\n".join(out)
