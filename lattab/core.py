"""DataFrame -> LaTeX table conversion."""

from __future__ import annotations

import re
from typing import Mapping

import pandas as pd

from .styles import RuleStyle, get_style


def escape(text: str) -> str:
    """Escape LaTeX special characters in plain-text cells."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


_MATH_SPAN = re.compile(r"(\$[^$]*\$)")


def escape_mixed(text: str) -> str:
    """Escape text while keeping inline ``$...$`` math spans verbatim.

    Handles labels such as ``"$\\Delta$ FFR"``: the math span is passed
    through untouched, surrounding text is escaped.
    """
    parts = _MATH_SPAN.split(text)
    return "".join(p if i % 2 else escape(p) for i, p in enumerate(parts))


def _is_math(cell: str) -> bool:
    s = cell.strip()
    return s.startswith("$") and s.endswith("$") and len(s) > 1


def _fmt_value(value, digits: int, na_rep: str) -> str:
    try:
        if pd.isna(value):
            return na_rep
    except (TypeError, ValueError):  # array-like cells render as text
        pass
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _column_alignment(df, align: str | None, index: bool) -> str:
    if align is not None:
        return align
    n = len(df.columns) + (1 if index else 0)
    return "l" + "r" * (n - 1)


def to_latex(
    df,
    caption: str | None = None,
    label: str | None = None,
    notes: str | None = None,
    style: str | RuleStyle | None = None,
    digits: int = 3,
    index: bool = False,
    rename: Mapping[str, str] | None = None,
    align: str | None = None,
    full: bool = True,
    position: str = "h!",
    na_rep: str = "",
) -> str:
    """Convert a DataFrame to a LaTeX table string.

    Parameters
    ----------
    df : pandas.DataFrame
        Data to render. String cells are escaped automatically; cells wrapped
        in ``$...$`` are passed through verbatim so you can use math mode.
    na_rep : str
        Replacement for missing cells (NaN, None, pd.NA), empty by default.
        The replacement is escaped like other plain-text cells.
    caption, label : str, optional
        Table caption and \\label (only used when ``full=True``).
    notes : str, optional
        Footnotes rendered under the table in \\footnotesize.
    style : str or RuleStyle, optional
        One of ``"booktabs"``, ``"hline-hline"``, ``"double-outer"``,
        ``"hline"``, ``"grid"`` (or a custom :class:`~lattab.styles.RuleStyle`).
        ``"double-outer"`` uses double top and bottom rules and single interior rules.
        Default is ``"hline-hline"`` (double horizontal rules).
    digits : int
        Number of decimals for float cells.
    index : bool
        Include the DataFrame index as the first column.
    rename : mapping, optional
        Rename column headers, the index name, and displayed index labels.
    align : str, optional
        Column specification, e.g. ``"lcc"``. Default is first column ``l``,
        the rest ``r``.
    full : bool
        If True (default), wrap in a ``table`` environment with caption,
        label, and notes. If False, return only the ``tabular``.
    position : str
        Float placement specifier when ``full=True``.

    Returns
    -------
    str
        The LaTeX source.
    """
    rules = get_style(style)
    rename = rename or {}
    headers = [rename.get(str(c), str(c)) for c in df.columns]
    headers = [escape_mixed(h) for h in headers]

    colspec = _column_alignment(df, align, index)
    lines: list[str] = []
    if index:
        try:
            name_missing = bool(pd.isna(df.index.name))
        except (TypeError, ValueError):
            name_missing = False
        ind_name = None if name_missing else rename.get(str(df.index.name), str(df.index.name))
    else:
        ind_name = None

    lines.append(r"\begin{tabular}{" + colspec + "}")
    lines.append(rules.top)
    if any(headers) or (index and ind_name not in ("None", "")):
        head = ([escape(ind_name) if ind_name and not _is_math(ind_name) else (ind_name or "")] if index else []) + headers
        lines.append(" & ".join(head) + r" \\")
        lines.append(rules.mid)
    # itertuples is the fast path; duplicated column names fall back to iterrows.
    if df.columns.duplicated().any():
        rows = (tuple(row) for row in df.iterrows())
    else:
        rows = df.itertuples(index=False, name=None)
    for idx, values in zip(df.index, rows):
        cells = []
        if index:
            try:
                missing = bool(pd.isna(idx))
            except (TypeError, ValueError):
                missing = False
            idx_cell = na_rep if missing else rename.get(str(idx), str(idx))
            cells.append(idx_cell if _is_math(idx_cell) else escape(idx_cell))
        for v in values:
            cell = _fmt_value(v, digits, na_rep)
            cells.append(cell if _is_math(cell) or re.fullmatch(r"-?[\d.,]+", cell) else escape(cell))
        lines.append(" & ".join(cells) + r" \\")
    lines.append(rules.bottom)
    lines.append(r"\end{tabular}")

    body = "\n".join(lines)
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
