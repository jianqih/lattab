"""Regression results -> LaTeX table (statsmodels and statsmodels-like)."""

from __future__ import annotations

from typing import Mapping, Sequence

import pandas as pd

from .core import escape, escape_mixed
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
    return pd.DataFrame(
        {"coef": params, "se": result.bse, "pvalue": result.pvalues},
        index=params.index,
    ).rename(index=str)


def _label(name) -> str:
    """Escape a row label while keeping inline ``$...$`` math verbatim."""
    return escape_mixed(str(name))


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
) -> str:
    """Render one or more fitted models as a LaTeX regression table.

    Works with ``statsmodels`` results objects (OLS and friends). Any object
    exposing ``params``, ``bse``, ``pvalues``, ``nobs``, and ``rsquared``
    attributes works the same way.

    Parameters
    ----------
    models : sequence
        Fitted model results, e.g. ``[m1, m2]``.
    model_names : sequence of str, optional
        Column headers. Default is the dependent variable name when
        available (``model.endog_names``), otherwise "Model 1", ...
    style : str or RuleStyle, optional
        See :func:`lattab.core.to_latex`. Default ``"hline-hline"``.
    rename : mapping, optional
        Pretty names for coefficient rows.
    stars : sequence of float
        Significance thresholds, ordered from largest to smallest
        (default ``(0.1, 0.05, 0.01)`` -> *, **, ***).
        Each cutoff strictly above the p-value contributes one star.
    show_const : bool
        Include the intercept row.
    extra_rows : mapping, optional
        Additional bottom rows, e.g. ``{"SE type": ["HC3", "HC3"]}``.
    full, position, caption, label, notes
        See :func:`lattab.core.to_latex`.
    """
    rules = get_style(style)
    rename = rename or {}
    n_models = len(models)
    if not n_models:
        raise ValueError("models must contain at least one fitted result")
    model_names = list(model_names) if model_names is not None else [
        getattr(getattr(m, "model", None), "endog_names", None) or f"Model {i + 1}"
        for i, m in enumerate(models)
    ]
    if len(model_names) != n_models:
        raise ValueError("model_names must contain one name per model")

    # Ordered coefficient list: union across models, intercept last.
    statistics = [_coefficient_statistics(m) for m in models]
    names = list(dict.fromkeys(name for frame in statistics for name in frame.index))
    const_names = {"Intercept", "const", "Constant"}
    coef_names = [k for k in names if k not in const_names]
    const = [k for k in names if k in const_names]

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
    lines.append(rules.mid)

    def row(label_key, top: bool) -> None:
        key = str(label_key)
        # Label appears only on the coefficient line; the SE line stays blank
        # so coef and (se) stack within the same column.
        name = "" if not top else _label(rename.get(key, key))
        cells = [cell(frame, key, top) for frame in statistics]
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")

    for k in coef_names:
        row(k, top=True)
        row(k, top=False)
    if show_const and const:
        for k in const:
            row(k, top=True)
            row(k, top=False)
    lines.append(rules.mid)

    def bottom_row(label: str, values: Sequence[str]) -> None:
        lines.append(f"{_label(label)} & " + " & ".join(values) + r" \\")

    bottom_row("Observations", [f"{int(m.nobs)}" for m in models])
    bottom_row("$R^2$", [f"{float(m.rsquared):.{digits}f}" for m in models])
    if extra_rows:
        for lab, vals in extra_rows.items():
            bottom_row(lab, list(vals))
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
