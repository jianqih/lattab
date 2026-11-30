"""Run from the repository root with PYTHONPATH=. in a fresh Python process."""
import resource
import sys

import numpy as np
import pandas as pd

from lattab import fit_regression


def main():
    rng = np.random.default_rng(395)
    firms = 10_000
    periods = 12
    n = firms * periods
    firm = np.repeat(np.arange(firms), periods)
    year = np.tile(np.arange(periods), firms)
    x, z, u, v = rng.normal(size=(4, n))
    d = z + u + rng.normal(size=firms)[firm]
    y = 1.5 * d + x + u + v + rng.normal(size=firms)[firm] + year / 3
    data = pd.DataFrame(dict(y=y, x=x, d=d, z=z, firm=firm, year=year))
    fit = fit_regression(data, "y", "x", endogenous="d", instruments="z",
                         clusters="firm", fixed_effects=["firm", "year"], absorb_iv=True)
    assert fit.result.nobs == n and abs(fit.result.params["d"] - 1.5) < 0.03
    assert fit.first_stage_diagnostics.at["d", "f.dist"] == "chi2(1)"
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mib = rss / (1024 ** 2 if sys.platform == "darwin" else 1024)
    print(f"{n} rows, {firms} firms, {periods} periods")
    print(f"IV slope = {fit.result.params['d']:.6f}, peak process RSS = {mib:.1f} MiB")


if __name__ == "__main__":
    main()
