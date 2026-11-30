"""OLS and instrumental variables with named regressors and fixed effects."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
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

    absorbed_totals: pd.Series | None = None
    absorbed_rank: int | None = None

    @property
    def rsquared_inclusive(self):
        if self.absorbed_totals is None:
            return self.result.rsquared
        total = self.absorbed_totals[self.dependent]
        return 1 - self.result.resid_ss / total if total else np.nan

    @property
    def rsquared_within(self):
        if self.absorbed_totals is not None:
            return self.result.rsquared
        return getattr(self.result, "absorbed_rsquared", None)

    @cached_property
    def first_stage_diagnostics(self):
        """First-stage results on the original outcome scale and FE degrees of freedom."""
        first = self.result.first_stage
        diagnostics = first.diagnostics
        if self.absorbed_totals is None:
            return diagnostics
        from scipy.stats import chi2, f

        diagnostics = diagnostics.copy()
        q = len(self.instruments)
        for name, stage in first.individual.items():
            total = self.absorbed_totals[name]
            diagnostics.loc[name, "rsquared"] = 1 - stage.resid_ss / total if total else np.nan
            if self.result.cov_type in ("unadjusted", "homoskedastic"):
                stat = diagnostics.loc[name, "f.stat"]
                if self.absorbed_rank is None:
                    # Three or more dimensions have no exact pairwise FE rank.
                    diagnostics.loc[name, ["f.stat", "f.pval", "f.dist"]] = (
                        q * stat, chi2.sf(q * stat, q), f"chi2({q})",
                    )
                else:
                    df = stage.df_resid - self.absorbed_rank
                    if df <= 0:
                        raise ValueError("no residual degrees of freedom for the first-stage F test")
                    diagnostics.loc[name, ["f.pval", "f.dist"]] = f.sf(stat, q, df), f"F({q},{df})"
        return diagnostics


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


def _absorb_iv(numeric, effects, dependent, exog, endogenous, instruments, cov_type):
    """Remove the joint FE space from outcome, regressors and instruments."""
    import pyhdfe

    ids = np.column_stack([effects[name].cat.codes for name in effects])
    need_rank = cov_type == "unadjusted" and effects.shape[1] <= 2
    algorithm = pyhdfe.create(
        ids, drop_singletons=False, compute_degrees=need_rank,
        options={"tol": 1e-12} if effects.shape[1] > 1 else None,
    )
    # Standardize before the projection so its stopping tolerance is unit-free.
    centered = numeric - numeric.mean()
    scales = centered.std(ddof=0).replace(0, 1)
    within = algorithm.residualize((centered / scales).to_numpy())
    # Numerical dust after projecting out a term cannot identify its slope.
    absorbed = np.linalg.norm(within, axis=0) <= 1e-10 * np.sqrt(len(numeric))
    if absorbed.any():
        names = ", ".join(numeric.columns[absorbed])
        raise ValueError(f"no within-effect variation in: {names}")
    frame = pd.DataFrame(within, index=numeric.index, columns=numeric.columns)
    for columns in ((*exog, *endogenous), (*exog, *instruments)):
        design = frame.loc[:, list(columns)].to_numpy()
        # Projection error can leave tiny singular values in exactly collinear
        # combinations, e.g. when an instrument equals a control plus firm FE.
        if np.linalg.matrix_rank(design, tol=1e-10 * np.sqrt(len(design))) < len(columns):
            raise ValueError(f"no full column rank after absorbing fixed effects: {columns}")
    frame = frame.mul(scales)
    totals = centered[[dependent, *endogenous]].pow(2).sum()
    # pyhdfe counts FE rank after peeling singletons, even when retained.
    rank = algorithm.degrees + algorithm.singletons if need_rank else None
    return frame, totals, rank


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
    absorb_iv: bool = False,
) -> FittedRegression:
    """Fit OLS or two-stage least squares, with an intercept.

    Supply column names. The outcome, controls, endogenous regressors and
    excluded instruments must be numeric. Each fixed effect is categorical,
    including integer years. Rows missing any field used in this specification
    are dropped together. The input DataFrame and its index are preserved.

    OLS absorbs additive fixed effects. For IV, treatment-coded fixed effects
    enter both stages as included instruments. This IV design is dense, so
    its memory usage grows with the number of observed levels. For IV with
    additive fixed effects, pass absorb_iv=True to remove those effects
    before both stages. This mode reports slopes only and retains singleton
    observations. Its native result uses within-transformed data. Use
    rsquared_inclusive and first_stage_diagnostics on the returned fit for
    original-scale statistics. For unadjusted covariance with three or more
    varying effects the excluded-instrument test uses an asymptotic chi-square.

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
    # A one-level effect is already spanned by the intercept.
    varying = pd.DataFrame({
        e: pd.Categorical(sample[e]).remove_unused_categories()
        for e in effects if sample[e].nunique() > 1
    }, index=sample.index)
    absorb = absorb_iv and bool(endogenous) and not varying.empty
    totals = rank = None
    if absorb:
        numeric, totals, rank = _absorb_iv(numeric, varying, dependent, exog, endogenous, instruments, cov_type)
    y = numeric[dependent]
    x = numeric.loc[:, list(exog)].copy()
    if not absorb:
        x.insert(0, "const", 1.0)
    terms = (*x.columns, *endogenous)
    if not endogenous and not varying.empty:
        model = AbsorbingLS(y, x, absorb=varying)
    else:
        if endogenous and not varying.empty and not absorb:
            x = pd.concat([x, _effect_indicators(varying, roles)], axis=1)
        endog = numeric[list(endogenous)] if endogenous else None
        excluded = numeric[list(instruments)] if instruments else None
        model = IV2SLS(y, x if x.shape[1] else None, endog, excluded)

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
    return FittedRegression(result, dependent, terms, effects, endogenous, instruments, clusters, counts, totals, rank)
