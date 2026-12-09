"""HAR and HAR-VIX regressions for one variance measure.

For a daily variance series v (decimals) and an origin date t:

    daily    v_t
    weekly   v_t^(5)  = mean(v_t, ..., v_{t-4})
    monthly  v_t^(22) = mean(v_t, ..., v_{t-21})
    target   y_t^(h)  = mean(v_{t+1}, ..., v_{t+h})          (same measure as the predictors)
    IV_t              = (VIX_t / 100)^2 / 252                 (VIX close on day t)

    HAR      y = b0 + bd v + bw v5 + bm v22 + u
    HAR-VIX  y = b0 + bd v + bw v5 + bm v22 + g IV + u

All features and the VIX are dated at the origin t and use data up to the close of t.
Missing values stay missing, they are never replaced by zero.

Everything is estimated in units of 1e-4 (so a variance of 0.0001 is 1.0) to keep the
regressions well scaled; forecasts are converted back to decimals.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

SCALE = 1e4
WEEK, MONTH = 5, 22
HORIZONS = (1, 5, 22)
FLOOR = 1e-8  # absolute lower limit for any variance forecast (decimals)


DAY_COUNT = 252  # trading-day convention; NSE has roughly 248-250 sessions, 365 is calendar-day


def implied_variance(vix_close: pd.Series, day_count: float = DAY_COUNT) -> pd.Series:
    """India VIX (annualised volatility in %) to a daily variance: (VIX/100)^2 / day_count.

    day_count is the number of days the annual variance is spread over. 252 treats VIX as
    per trading day (matches a per-trading-day target). 365 would be a calendar-day convention.
    """
    if day_count <= 0:
        raise ValueError("day_count must be positive")
    return (vix_close.astype(float) / 100.0) ** 2 / float(day_count)


def har_components(v: pd.Series) -> pd.DataFrame:
    """Daily, weekly and monthly variance at each origin date (NaN until enough valid days)."""
    return pd.DataFrame({"d": v, "w": v.rolling(WEEK).mean(), "m": v.rolling(MONTH).mean()})


def har_target(v: pd.Series, h: int) -> pd.Series:
    """Mean variance over the NEXT h trading days, stored at the origin date."""
    return v.rolling(h).mean().shift(-h)


def hac_lags(n_obs: int, h: int) -> int:
    """Newey-West lag: (h - 1) for the overlap of the h-day targets, plus the
    Newey-West (1994) rule floor(4 (T/100)^(2/9)) for remaining autocorrelation."""
    return (h - 1) + int(np.floor(4 * (n_obs / 100) ** (2 / 9)))


@dataclass
class Samples:
    """Origin dates for one horizon. All models at that horizon use exactly these dates."""
    h: int
    train: pd.DatetimeIndex
    test: pd.DatetimeIndex


def split_origins(index: pd.DatetimeIndex, complete: pd.Series, h: int, train_start, train_end, test_start) -> Samples:
    """Training and test origins that cannot leak.

    Train: origins from train_start whose whole target window (t+1 ... t+h) is on or before train_end.
    Test:  origins whose target window starts on or after test_start, i.e. origin >= the last training day.
    Origins in between (targets straddling the split) are dropped.
    Only dates where every feature and target is available are kept.
    """
    pos = pd.Series(np.arange(len(index)), index=index)
    last_train = pos[:train_end].iloc[-1]
    first_test = pos[test_start:].iloc[0]
    train = pos[(pos.index >= pd.Timestamp(train_start)) & (pos <= last_train - h)].index
    test = pos[pos >= max(last_train, first_test - 1)].index
    ok = complete[complete].index
    return Samples(h, train.intersection(ok), test.intersection(ok))


@dataclass
class HarFit:
    name: str
    measure: str
    h: int
    with_vix: bool
    result: object          # statsmodels OLS result with HAC covariance
    lags: int
    floor: float = FLOOR

    @property
    def columns(self):
        return list(self.result.params.index)

    def table(self) -> pd.DataFrame:
        r = self.result
        return pd.DataFrame({"coef": r.params, "hac_se": r.bse, "t": r.tvalues, "p": r.pvalues})

    def predict(self, features: pd.DataFrame) -> pd.Series:
        """Forecast in decimals, never below self.floor (OLS can return negative variances)."""
        return self.raw_predict(features).clip(lower=self.floor)

    def raw_predict(self, features: pd.DataFrame) -> pd.Series:
        x = sm.add_constant(features[[c for c in self.columns if c != "const"]] * SCALE, has_constant="add")
        return (x[self.columns] @ self.result.params) / SCALE


def regressors(components: pd.DataFrame, iv: pd.Series | None) -> pd.DataFrame:
    x = components[["d", "w", "m"]].copy()
    if iv is not None:
        x["iv"] = iv
    return x


def fit_har(name, measure, h, x_train: pd.DataFrame, y_train: pd.Series, with_vix: bool) -> HarFit:
    """OLS of the h-day-ahead mean variance on the HAR components (and IV), HAC standard errors."""
    lags = hac_lags(len(y_train), h)
    exog = sm.add_constant(x_train * SCALE)
    res = sm.OLS(y_train * SCALE, exog).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return HarFit(name, measure, h, with_vix, res, lags, floor=forecast_floor(res, y_train))


def forecast_floor(result, y_train: pd.Series) -> float:
    """Lowest variance the model is allowed to forecast.

    The smallest in-sample fitted value if it is positive (so a forecast is never below
    anything the model produced in training), otherwise the 1st percentile of the training
    targets. Uses training data only. A fixed tiny floor makes QLIKE explode.
    """
    lowest = result.fittedvalues.min() / SCALE
    return float(lowest) if lowest > FLOOR else float(max(y_train.quantile(0.01), FLOOR))
