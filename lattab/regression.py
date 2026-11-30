"""Render fitted regressions side by side in LaTeX."""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import groupby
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
    comparison: tuple[str, str] | None = None
    probability_outcome: str | None = None
    fitted: FittedRegression | None = None


def _column(fitted) -> _Column:
    if isinstance(fitted, FittedRegression):
        result = fitted.result
        return _Column(
            result, _coefficient_statistics(result).loc[list(fitted.terms)],
            fitted.dependent, "2SLS" if fitted.endogenous else "OLS",
            fitted.fixed_effects, fitted.endogenous, fitted.instruments,
            tuple(zip(fitted.clusters, fitted.cluster_counts)), fitted=fitted,
        )

    model = getattr(fitted, "model", None)
    dependent = getattr(model, "dependent", None)
    outcome_names = getattr(dependent, "cols", None) or getattr(dependent, "vars", [])
    outcome = getattr(model, "endog_names", None) or next(iter(outcome_names), "")
    estimator = type(model).__name__ if model is not None else ""
    if estimator == "GLM" and getattr(model, "family", None) is not None:
        estimator = f"GLM ({type(model.family).__name__})"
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


def _model_columns(fitted) -> list[_Column]:
    model = getattr(fitted, "model", None)
    # MNLogit numbers its fitted equations from zero in params, while
    # category zero in the model's outcome map is the omitted reference.
    categories = getattr(model, "_ynames_map", None)
    if categories is None or getattr(fitted.params, "ndim", 0) != 2:
        return [_column(fitted)]
    params = pd.DataFrame(fitted.params)
    errors = pd.DataFrame(fitted.bse)
    pvalues = pd.DataFrame(fitted.pvalues)
    columns = []
    for j in range(params.shape[1]):
        statistics = pd.DataFrame({
            "coef": params.iloc[:, j], "se": errors.iloc[:, j], "pvalue": pvalues.iloc[:, j],
        })
        statistics.index = list(map(str, model.exog_names))
        columns.append(_Column(
            fitted, statistics, model.endog_names, "MNLogit", None, (), (), (),
            (str(categories[j + 1]), str(categories[0])),
        ))
    return columns


def _marginal_effect_columns(fitted) -> list[_Column]:
    """Summarize probability derivatives averaged over the estimation sample."""
    from statsmodels.discrete.discrete_model import Logit, MNLogit, Probit

    model = getattr(fitted, "model", None)
    if not isinstance(model, (Logit, MNLogit, Probit)):
        raise ValueError("marginal_effects requires fitted statsmodels Logit, Probit or MNLogit results")

    margins = fitted.get_margeff(at="overall", method="dydx")
    # Statsmodels excludes constant columns from the derivative vector.
    terms = [str(term) for term, varying in zip(model.exog_names, model.exog.var(axis=0) != 0)
             if varying]
    if isinstance(model, MNLogit):
        outcomes = [str(model._ynames_map[j]) for j in range(int(model.J))]
    else:
        outcomes = ["1"]

    shape = (len(terms), len(outcomes))
    estimates = margins.margeff.reshape(shape)
    errors = margins.margeff_se.reshape(shape)
    pvalues = margins.pvalues.reshape(shape)
    intervals = margins.conf_int().reshape(len(terms), 2, len(outcomes))
    columns = []
    for j, outcome in enumerate(outcomes):
        statistics = pd.DataFrame({
            "coef": estimates[:, j], "se": errors[:, j], "pvalue": pvalues[:, j],
            "lower": intervals[:, 0, j], "upper": intervals[:, 1, j],
        }, index=terms)
        columns.append(_Column(
            fitted, statistics, model.endog_names, type(model).__name__, None, (), (), (),
            probability_outcome=outcome,
        ))
    return columns


def _add_confidence_intervals(group: list[_Column]) -> None:
    """Attach the backend's default 95% intervals in coefficient order."""
    result = group[0].result
    if not callable(getattr(result, "conf_int", None)):
        raise ValueError("inference='ci' requires a fitted result with conf_int()")
    intervals = result.conf_int()
    if group[0].comparison:
        # statsmodels stacks outcome blocks in the same order as params.
        values = intervals.to_numpy() if isinstance(intervals, pd.DataFrame) else intervals
        blocks = values.reshape(len(group), len(result.model.exog_names), 2)
        for col, block in zip(group, blocks):
            col.statistics[["lower", "upper"]] = block
    else:
        bounds = pd.DataFrame(intervals).copy()
        if isinstance(intervals, pd.DataFrame):
            bounds.index = bounds.index.map(str)
        else:
            bounds.index = group[0].statistics.index
        bounds.columns = ["lower", "upper"]
        group[0].statistics = group[0].statistics.join(bounds)


_DEFAULT_STATS = ("Observations", "$R^2$", "Pseudo $R^2$")
_STAT_ATTRIBUTES = {
    "Observations": ("nobs",),
    "$R^2$": ("rsquared_inclusive", "rsquared"),
    "Pseudo $R^2$": ("prsquared",),
    "Within $R^2$": ("rsquared_within", "absorbed_rsquared"),
}

# A cell that siunitx can parse as a plain number passes through unwrapped;
# any other S-column cell is braced so siunitx treats it as text.
_S_NUMBER = re.compile(r"-?\d+(\.\d+)?$")


def _siunitx_column_spec(columns, selected, digits: int, first_stage: bool) -> str:
    """One S-column specification sized to every number the table displays."""
    values: list[float] = []
    for col in columns:
        for kind in ("coef", "se", "lower", "upper"):
            if kind in col.statistics:
                numbers = pd.to_numeric(col.statistics[kind], errors="coerce").dropna()
                values.extend(float(v) for v in numbers)
        for name in selected:
            if name == "Clusters":
                continue
            for attr in _STAT_ATTRIBUTES[name]:
                if col.fitted and attr in ("rsquared_inclusive", "rsquared_within"):
                    value = getattr(col.fitted, attr)
                else:
                    value = getattr(col.result, attr, None)
                if value is not None:
                    values.append(float(value))
                    break
        if first_stage and col.endogenous:
            diagnostics = (
                col.fitted.first_stage_diagnostics if col.fitted
                else col.result.first_stage.diagnostics
            )
            if diagnostics is not None:
                for column in ("f.stat", "partial.rsquared"):
                    numbers = pd.to_numeric(diagnostics[column], errors="coerce").dropna()
                    values.extend(float(v) for v in numbers)
    width = max((len(f"{abs(v):.0f}") for v in values), default=1)
    return (
        f"S[table-format=-{max(width, 1)}.{digits},"
        " input-symbols={(,)},"
        " table-space-text-post=3em]"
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
    summary_stats: Sequence[str] | None = None,
    stat_digits: Mapping[str, int] | None = None,
    inference: str = "se",
    marginal_effects: bool = False,
    column_groups: Sequence[str] | None = None,
    control_groups: Mapping[str, str | Sequence[str]] | None = None,
    keep: str | Sequence[str] | None = None,
    show_model_info: bool | None = None,
    show_first_stage: bool = False,
    fe_style: str = "yes_no",
    siunitx: bool = False,
    resize: bool = False,
    longtable: bool = False,
) -> str:
    """Render one or more fitted models as a LaTeX regression table.

    Accepts ``fit_regression``, statsmodels and linearmodels results in any
    order. MNLogit uses one column per non-reference outcome. Model names and
    extra row cells apply to all columns of their input model.
    Coefficients align by name and absent estimates leave empty cells.

    Parameters
    ----------
    models : sequence
        Fitted model results, e.g. ``[m1, m2]``.
    model_names : sequence of str, optional
        Column headers. Detailed tables use numbered columns by default.
        Compact tables use the dependent variable name when available.
    summary_stats : sequence of str, optional
        Ordered summary labels: Observations, $R^2$, Pseudo $R^2$, Within $R^2$,
        or Clusters. Explicitly requested unavailable cells are blank.
    stat_digits : mapping, optional
        Decimal places per summary label, before renaming.
    inference : {"se", "ci"}
        Show standard errors in parentheses or native 95% intervals in brackets.
    marginal_effects : bool
        For statsmodels Logit, Probit and MNLogit, report average derivatives of
        predicted probabilities from get_margeff(at="overall", method="dydx").
        Statsmodels treats binary regressors as continuous for these derivatives.
        Binary Logit and Probit report the event probability; MNLogit includes
        every category.
    column_groups : sequence of str, optional
        One group label per input model. Adjacent equal labels share a header.
    control_groups : mapping, optional
        Map each row label to coefficient names before renaming. Report full,
        partial or absent inclusion based on the fitted terms, even when keep
        hides them. Full and absent groups follow fe_style.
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
    siunitx : bool
        Typeset coefficient columns as siunitx ``S`` columns so numbers align
        on the decimal marker. Coefficient stars ride in braces behind each
        number, standard errors keep their parentheses, and every other cell
        is braced as text. The output requires ``\\usepackage{siunitx}`` and
        prints a reminder comment as its first line.
    resize : bool
        Wrap the tabular in ``\\resizebox{\\linewidth}{!}`` so wide tables fit
        the text block. Requires ``\\usepackage{graphicx}``.
    longtable : bool
        Render a ``longtable`` that repeats its header on every page instead
        of a floating ``table`` environment; ``full`` and ``position`` are
        ignored, and the caption sits inside the longtable. Requires
        ``\\usepackage{longtable}``.
    full, position, caption, label, notes
        See :func:`lattab.core.to_latex`.
    """
    if inference not in ("se", "ci"):
        raise ValueError("inference must be se or ci")
    selected = _DEFAULT_STATS if summary_stats is None else summary_stats
    stat_digits = stat_digits or {}
    unknown = (set(selected) | set(stat_digits)).difference(_STAT_ATTRIBUTES, {"Clusters"})
    if unknown:
        raise ValueError(f"unknown summary statistic: {', '.join(sorted(unknown))}")
    if any(not isinstance(n, int) or n < 0 for n in stat_digits.values()):
        raise ValueError("stat_digits must contain nonnegative integers")
    if fe_style not in ("yes_no", "checkmark"):
        raise ValueError("fe_style must be yes_no or checkmark")
    if resize and longtable:
        raise ValueError("longtable cannot be wrapped in a resizebox; resize a tabular instead")
    included, absent = (r"$\checkmark$", "") if fe_style == "checkmark" else ("Yes", "No")
    rules = get_style(style)
    rename = rename or {}
    n_models = len(models)
    if not n_models:
        raise ValueError("models must contain at least one fitted result")
    if marginal_effects:
        groups = [_marginal_effect_columns(model) for model in models]
    else:
        groups = [_model_columns(model) for model in models]
        if inference == "ci":
            for group in groups:
                _add_confidence_intervals(group)
    columns = [col for group in groups for col in group]
    owners = [i for i, group in enumerate(groups) for _ in group]
    if show_model_info is None:
        show_model_info = any(isinstance(m, FittedRegression) or hasattr(m, "std_errors") for m in models)
    if model_names is None:
        model_names = [
            f"({i})" if show_model_info else group[0].dependent or f"Model {i}"
            for i, group in enumerate(groups, 1)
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
            mark = _stars(float(frame.at[key, "pvalue"]), stars)
            if siunitx and mark:
                return f"{coef:.{digits}f}{{{mark}}}"
            return f"{coef:.{digits}f}{mark}"
        if inference == "ci":
            interval = f"[{frame.at[key, 'lower']:.{digits}f}, {frame.at[key, 'upper']:.{digits}f}]"
            return f"{{{interval}}}" if siunitx else interval
        se = float(frame.at[key, "se"])
        return f"({se:.{digits}f})"

    lines: list[str] = []
    lines.append(rules.top)  # the \begin{tabular} line is prepended before rendering

    def table_row(label: str, values: Sequence[str], numeric: bool = False) -> None:
        cells = []
        for value in values:
            if siunitx and not numeric and value and not _S_NUMBER.match(value):
                value = f"{{{value}}}"
            cells.append(value)
        lines.append(f"{_label(label)} & " + " & ".join(cells) + r" \\")

    def header_cell(name, width):
        label = _label(name)
        if width > 1:
            return rf"\multicolumn{{{width}}}{{c}}{{{label}}}"
        return f"{{{label}}}" if siunitx else label

    header_start = len(lines)
    if column_groups is not None:
        if isinstance(column_groups, str) or len(column_groups) != n_models:
            raise ValueError("column_groups must contain one label per model")
        spans = groupby(column_groups[i] for i in owners)
        table_row("", [header_cell(name, sum(1 for _ in run)) for name, run in spans], numeric=True)
    table_row("", [header_cell(name, len(group)) for name, group in zip(model_names, groups)], numeric=True)

    if show_model_info:
        table_row(rename.get("Dependent variable", "Dep. var."), [display(col.dependent) for col in columns])
        table_row(rename.get("Estimator", "Est."), [_label(col.estimator) for col in columns])
    if marginal_effects:
        table_row(rename.get("Average marginal effect", "AME on probability"), [
            f"Pr({display(col.dependent)} = {display(col.probability_outcome)})" for col in columns
        ])
    elif any(col.comparison for col in columns):
        table_row(rename.get("Outcome", "Outcome"), [
            " vs. ".join(map(display, col.comparison)) if col.comparison else ""
            for col in columns
        ])
    lines.append(rules.mid)
    header_end = len(lines)

    for key in terms:
        if show_const or key not in const_names:
            table_row(rename.get(key, key), [cell(frame, key, True) for frame in statistics], numeric=True)
            table_row("", [cell(frame, key, False) for frame in statistics], numeric=True)
    lines.append(rules.mid)

    for label_text, members in (control_groups or {}).items():
        members = {members} if isinstance(members, str) else set(members)
        if not members:
            raise ValueError(f"control group {label_text!r} must contain at least one term")
        unknown = members.difference(names)
        if unknown:
            raise ValueError(f"unknown control group terms: {', '.join(sorted(unknown))}")
        indicators = []
        for frame in statistics:
            present = members.intersection(frame.index)
            if present == members:
                indicators.append(included)
            elif present:
                indicators.append("Partial")
            else:
                indicators.append(absent)
        table_row(label_text, indicators)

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
        diagnostics = [
            (col.fitted.first_stage_diagnostics if col.fitted else col.result.first_stage.diagnostics)
            if col.endogenous else None for col in columns
        ]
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

    for name in selected:
        precision = stat_digits.get(name, 0 if name in ("Observations", "Clusters") else digits)
        cells = []
        for col in columns:
            if name == "Clusters":
                cells.append(", ".join(f"{n:.{precision}f}" for _, n in col.clusters))
                continue
            value = None
            for attr in _STAT_ATTRIBUTES[name]:
                if col.fitted and attr in ("rsquared_inclusive", "rsquared_within"):
                    value = getattr(col.fitted, attr)
                else:
                    value = getattr(col.result, attr, None)
                if value is not None:
                    break
            cells.append(f"{value:.{precision}f}" if pd.notna(value) else "")
        if summary_stats is not None or any(cells):
            table_row(rename.get(name, name), cells)
    if extra_rows:
        for lab, vals in extra_rows.items():
            values = list(vals)
            if len(values) != n_models:
                raise ValueError(f"extra row {lab!r} must contain one cell per model")
            table_row(lab, [_label(values[i]) for i in owners])
    lines.append(rules.bottom)

    if siunitx:
        spec = "l" + _siunitx_column_spec(columns, selected, digits, show_first_stage) * len(columns)
    else:
        spec = "l" + "c" * len(columns)
    requirements = [
        f"% Requires: \\usepackage{{{package}}}"
        for package, needed in (("siunitx", siunitx), ("longtable", longtable)) if needed
    ]

    if longtable:
        head = lines[header_start:header_end]
        out = [f"\\begin{{longtable}}{{{spec}}}"]
        if caption:
            entry = f"\\caption{{{escape(caption)}}}"
            if label:
                entry += f"\\label{{{label}}}"
            out.append(entry + " \\\\")
        out.append(rules.top)
        out += head
        out.append(r"\endfirsthead")
        out.append(rules.top)
        out += head
        out.append(r"\endhead")
        out += lines[header_end:]
        out.append(r"\end{longtable}")
        if notes:
            out.append(
                "\\begin{flushleft}\n"
                "\\footnotesize{\\emph{Notes}: " + escape_mixed(notes) + "}\n"
                "\\end{flushleft}"
            )
        return "\n".join(requirements + out)

    lines.insert(0, r"\begin{tabular}{" + spec + "}")
    lines.append(r"\end{tabular}")

    body = "\n    ".join(lines)
    if resize:
        body = "\\resizebox{\\linewidth}{!}{%\n    " + body + "\n    }"
    if not full:
        return "\n".join(requirements + [body])

    out = requirements + [f"\\begin{{table}}[{position}]", r"    \centering"]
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
