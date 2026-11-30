"""Compare specifications fitted to one DataFrame."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import pandas as pd

from .estimation import FittedRegression, _names, fit_regression


def fit_regressions(
    data: pd.DataFrame,
    specifications: Sequence[Mapping[str, Any]],
    *,
    common_sample: bool = False,
) -> list[FittedRegression]:
    """Fit a sequence of fit_regression keyword specifications on one dataset.

    By default each specification uses its own complete cases. With
    common_sample=True, select rows complete across all specifications before
    fitting. Selection preserves source row order, including duplicate index
    labels. Missing values in unused columns have no effect.
    """
    if not specifications:
        raise ValueError("specifications must contain at least one regression")
    sample = data
    if common_sample:
        required = []
        for spec in specifications:
            dependent = spec.get("dependent")
            if not isinstance(dependent, str) or not dependent:
                raise ValueError("each specification needs a dependent column name")
            required.append(dependent)
            for role in ("exog", "endogenous", "instruments", "fixed_effects", "clusters"):
                required.extend(_names(spec.get(role, ()), role))
        fields = list(dict.fromkeys(required))
        missing = [name for name in fields if name not in data]
        if missing:
            raise ValueError(f"columns missing from data: {', '.join(missing)}")
        sample = data.dropna(subset=fields)
        if sample.empty:
            raise ValueError("no complete observations common to all specifications")
    return [fit_regression(sample, **spec) for spec in specifications]
