"""OLS and instrumental variables with named regressors and fixed effects."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FittedRegression:
    """A native linearmodels result and the specification used in a table."""

    result: Any
    dependent: str
    terms: tuple[str, ...]
    fixed_effects: tuple[str, ...]
    endogenous: tuple[str, ...]
    instruments: tuple[str, ...]
    clusters: tuple[str, ...]
    cluster_counts: tuple[int, ...]


def _names(value: str | Sequence[str], role: str) -> tuple[str, ...]:
    names = (value,) if isinstance(value, str) else tuple(value)
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError(f"{role} must contain nonempty column names")
    if len(set(names)) != len(names):
        raise ValueError(f"{role} contains a duplicate column")
    return names


def _effect_indicators(effects: pd.DataFrame, reserved: Sequence[str]) -> pd.DataFrame:
    """Choose a basis for the categorical effects conditional on the intercept."""
    from scipy.linalg import qr

    dummies = pd.get_dummies(effects, drop_first=True, dtype=float)
    if effects.shape[1] > 1:
        # Nested effects and disconnected panels can have redundant indicators
        # even after removing one reference category per effect.
        values = dummies.to_numpy()
        _, triangular, order = qr(values - values.mean(axis=0), mode="economic", pivoting=True)
        diagonal = np.abs(triangular.diagonal())
        tolerance = diagonal.max() * max(values.shape) * np.finfo(float).eps
        rank = np.count_nonzero(diagonal > tolerance)
        dummies = dummies.iloc[:, sorted(order[:rank])]
    prefix = "_fe_"
    while any(name.startswith(prefix) for name in reserved):
        prefix = "_" + prefix
    dummies.columns = [f"{prefix}{i}" for i in range(dummies.shape[1])]
    return dummies


def fit_regression(
    data: pd.DataFrame,
    dependent: str,
    exog: str | Sequence[str] = (),
    *,
    endogenous: str | Sequence[str] = (),
    instruments: str | Sequence[str] = (),
    fixed_effects: str | Sequence[str] = (),
    clusters: str | Sequence[str] = (),
    cov_type: str | None = None,
) -> FittedRegression:
    """Fit OLS or two-stage least squares, with an intercept.

    Supply column names. The outcome, controls, endogenous regressors and
    excluded instruments must be numeric. Each fixed effect is categorical,
    including integer years. Rows missing any field used in this specification
    are dropped together. The input DataFrame and its index are preserved.

    OLS absorbs additive fixed effects. For IV, treatment-coded fixed effects
    enter both stages as included instruments. This IV design is dense, so
    its memory usage grows with the number of observed levels.

    The default covariance is heteroskedasticity-robust (HC0). Specify
    one or two cluster columns for clustered covariance, or request
    `cov_type="unadjusted"` for homoskedastic inference. Covariances use
    linearmodels' default without the finite-sample correction. Access the
    native result (and, for IV, its first stage) through `.result`.
    """
    try:
        from linearmodels.iv import AbsorbingLS, IV2SLS
    except ModuleNotFoundError as exc:
        if exc.name != "linearmodels":
            raise
        raise ImportError("fit_regression requires the lattab[econometrics] extra") from exc

    if not isinstance(dependent, str) or not dependent:
        raise ValueError("dependent must be one column name")
    exog = _names(exog, "exog")
    endogenous = _names(endogenous, "endogenous")
    instruments = _names(instruments, "instruments")
    effects = _names(fixed_effects, "fixed_effects")
    clusters = _names(clusters, "clusters")
    if bool(endogenous) != bool(instruments) or len(instruments) < len(endogenous):
        raise ValueError("IV requires at least one excluded instrument per endogenous regressor")
    if len(clusters) > 2:
        raise ValueError("clusters supports one or two columns")
    if cov_type is None:
        cov_type = "clustered" if clusters else "robust"
    if cov_type not in {"unadjusted", "robust", "clustered"}:
        raise ValueError("cov_type must be unadjusted, robust or clustered")
    if (cov_type == "clustered") != bool(clusters):
        raise ValueError("clustered covariance requires cluster columns and vice versa")

    roles = (dependent, *exog, *endogenous, *instruments, *effects)
    if len(set(roles)) != len(roles):
        raise ValueError("outcome, regressors, instruments and fixed effects must have distinct names")
    if "const" in (*exog, *endogenous, *instruments):
        raise ValueError("'const' is reserved for the fitted intercept")
    if not data.columns.is_unique:
        raise ValueError("data must have unique column names")
    required = list(dict.fromkeys((*roles, *clusters)))
    missing = [name for name in required if name not in data]
    if missing:
        raise ValueError(f"columns missing from data: {', '.join(missing)}")
    sample = data.loc[:, required].dropna()
    if sample.empty:
        raise ValueError("no complete observations for this specification")

    numeric = sample[[dependent, *exog, *endogenous, *instruments]].astype(float)
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("outcome, regressors and instruments must have finite numeric values")
    y = numeric[dependent]
    x = numeric.loc[:, list(exog)].copy()
    x.insert(0, "const", 1.0)
    # A one-level effect is already spanned by the intercept.
    varying = pd.DataFrame({
        e: pd.Categorical(sample[e]).remove_unused_categories()
        for e in effects if sample[e].nunique() > 1
    }, index=sample.index)
    terms = ("const", *exog, *endogenous)
    if not endogenous and not varying.empty:
        model = AbsorbingLS(y, x, absorb=varying)
    else:
        if endogenous and not varying.empty:
            x = pd.concat([x, _effect_indicators(varying, roles)], axis=1)
        endog = numeric[list(endogenous)] if endogenous else None
        excluded = numeric[list(instruments)] if instruments else None
        model = IV2SLS(y, x, endog, excluded)

    counts = tuple(int(sample[name].nunique()) for name in clusters)
    cov_options = {}
    if clusters:
        if min(counts) < 2:
            raise ValueError("each cluster column needs at least two groups in the estimation sample")
        # The covariance backend forms joint group IDs by multiplying the
        # two codes. Widen pandas' compact integers before that multiplication.
        cov_options["clusters"] = sample[list(clusters)].apply(
            lambda s: pd.Categorical(s).codes.astype("int64")
        )
    result = model.fit(cov_type=cov_type, **cov_options)
    return FittedRegression(result, dependent, terms, effects, endogenous, instruments, clusters, counts)
