"""Checks on the standardised residuals z = r / sigma."""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch


def residual_tests(x: pd.Series, lags: int = 10) -> dict:
    """Moments and tests for one series. For p-values, small means 'structure remains'."""
    x = x.dropna()
    return {"mean": x.mean(),
            "std": x.std(),
            "skew": stats.skew(x),
            "kurtosis": stats.kurtosis(x, fisher=False),  # normal = 3
            f"LB_z_p({lags})": acorr_ljungbox(x, lags=[lags]).lb_pvalue.iloc[0],
            f"LB_z2_p({lags})": acorr_ljungbox(x**2, lags=[lags]).lb_pvalue.iloc[0],
            f"ARCH_LM_p({lags})": het_arch(np.asarray(x), nlags=lags)[1],
            "JarqueBera_p": stats.jarque_bera(x).pvalue,
            "days": len(x)}


def diagnostics_table(r: pd.Series, z: pd.Series, train, test) -> pd.DataFrame:
    """Raw returns next to standardised residuals, so the improvement is visible."""
    return pd.DataFrame({"returns (train)": residual_tests(r.loc[train]),
                         "z (train)": residual_tests(z.loc[train]),
                         "returns (test)": residual_tests(r.loc[test]),
                         "z (test)": residual_tests(z.loc[test])}).T
