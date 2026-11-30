"""Rule styles controlling how horizontal lines are drawn in tables."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RuleStyle:
    """Horizontal rule commands for the top, interior, and bottom lines."""

    name: str
    top: str
    mid: str
    bottom: str

    def __str__(self) -> str:  # pragma: no cover - convenience only
        return self.name


BOOKTABS = RuleStyle("booktabs", r"\toprule", r"\midrule", r"\bottomrule")
# Double horizontal rules, as used in many econ journals (AER-style templates).
HHLINE = RuleStyle("hline-hline", r"\hline\hline", r"\hline\hline", r"\hline\hline")
DOUBLE_OUTER = RuleStyle("double-outer", HHLINE.top, r"\hline", HHLINE.bottom)
SINGLE = RuleStyle("hline", r"\hline", r"\hline", r"\hline")
GRID = RuleStyle("grid", r"\hline", r"\hline", r"\hline")

_STYLES: dict[str, RuleStyle] = {
    s.name: s for s in (BOOKTABS, HHLINE, DOUBLE_OUTER, SINGLE, GRID)
}


def get_style(style: str | RuleStyle | None) -> RuleStyle:
    """Resolve a style name (or RuleStyle) to a RuleStyle instance."""
    if style is None:
        return HHLINE
    if isinstance(style, RuleStyle):
        return style
    if style not in _STYLES:
        raise ValueError(
            f"Unknown style {style!r}; choose from {sorted(_STYLES)} "
            "or pass a custom RuleStyle."
        )
    return _STYLES[style]
