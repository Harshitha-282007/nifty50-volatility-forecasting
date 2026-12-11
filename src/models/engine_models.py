"""Models in the walk-forward engine's interface.

    model.name
    model.fit(data, horizons)   estimate parameters from `data` (everything up to the re-estimation date)
    model.forecast(data, h)     Series indexed like `data`: the forecast, made at the close of each day t,
                                of the MEAN daily variance over t+1 ... t+h

`data` has columns r, r2, parkinson, vix_close. A forecast for day t may use rows up to and
including t, nothing later. The engine enforces this by checking that re-forecasting from truncated data
gives the same number.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .arch_models import fit_arch
from .garch import fit_garch, mean_forecast
from .har import (DAY_COUNT, fit_har, har_components, har_target, implied_variance, regressors)


class GarchModel:
    name = "GARCH"

    def fit(self, data, horizons=None):
        self.fit_ = fit_garch(data.r)

    def forecast(self, data, h):
        return mean_forecast(self.fit_, data.r, h)

    def describe(self):
        f = self.fit_
        return {"omega": f.omega, "alpha": f.alpha, "beta": f.beta, "converged": f.converged}


class GjrTModel:
    name = "GJR-t"

    def fit(self, data, horizons=None):
        self.fit_ = fit_arch(data.r, "GJR", "t")

    def forecast(self, data, h):
        return self.fit_.mean_forecast(data.r, h)

    def describe(self):
        return {**{k: float(v) for k, v in self.fit_.params.items()}, "converged": self.fit_.converged}


class EwmaModel:
    """EWMA of r2 with a fixed lambda (RiskMetrics 0.94). Nothing is estimated; the forecast is flat in h."""
    name = "EWMA"

    def __init__(self, lam: float = 0.94, warmup: int = 20):
        self.lam, self.warmup = lam, warmup

    def fit(self, data, horizons=None):
        pass

    def forecast(self, data, h):
        out = data.r2.ewm(alpha=1 - self.lam, adjust=False).mean()
        out.iloc[: self.warmup] = np.nan
        return out

    def describe(self):
        return {"lambda": self.lam}


class Hv20Model:
    """Mean of r2 over the last 20 days, flat in h. Nothing is estimated."""
    name = "HV20"

    def fit(self, data, horizons=None):
        pass

    def forecast(self, data, h):
        return data.r2.rolling(20).mean()

    def describe(self):
        return {}


class VixOnlyModel:
    """c_h * IV_t, with c_h = mean(target) / mean(IV) over the training origins. One constant, no regression."""
    name = "VIX-only"

    def __init__(self, day_count: float = DAY_COUNT):
        self.day_count = day_count

    def fit(self, data, horizons):
        iv = implied_variance(data.vix_close, self.day_count)
        self.c_ = {}
        for h in horizons:
            y = har_target(data.r2, h)
            ok = y.notna() & iv.notna()
            self.c_[h] = float(y[ok].mean() / iv[ok].mean())

    def forecast(self, data, h):
        return self.c_[h] * implied_variance(data.vix_close, self.day_count)

    def describe(self):
        return {f"c_h{h}": c for h, c in self.c_.items()}


class HarModel:
    """HAR (or HAR-VIX) of the mean r2 over the next h days; one regression per horizon, HAC standard errors."""

    def __init__(self, with_vix: bool, day_count: float = DAY_COUNT):
        self.with_vix, self.day_count = with_vix, day_count
        self.name = "HAR-VIX" if with_vix else "HAR-RV"

    def _features(self, data):
        iv = implied_variance(data.vix_close, self.day_count) if self.with_vix else None
        return regressors(har_components(data.r2), iv)

    def fit(self, data, horizons):
        x = self._features(data)
        self.fits_ = {}
        for h in horizons:
            y = har_target(data.r2, h)          # the last h origins have no complete target and drop out
            ok = x.notna().all(axis=1) & y.notna()
            fit = fit_har(self.name, "CC", h, x[ok], y[ok], self.with_vix)
            # A level regression can forecast a negative variance. The floor is the lowest 22-day mean of r2
            # in the TRAINING window: a forecast below the quietest month ever seen is not credible, and the
            # 1st percentile of daily r2 (what fit_har uses) is about zero, which makes QLIKE explode.
            fit.floor = float(x.loc[ok, "m"].min())
            self.fits_[h] = fit

    def forecast(self, data, h):
        x = self._features(data)
        ok = x.notna().all(axis=1)
        return self.fits_[h].predict(x[ok]).reindex(data.index)

    def floored(self, data, h):
        """True on the days where the regression's own forecast is below the floor (so the floor is used)."""
        x = self._features(data)
        ok = x.notna().all(axis=1)
        f = self.fits_[h]
        return (f.raw_predict(x[ok]) < f.floor).reindex(data.index, fill_value=False)

    def describe(self):
        out = {}
        for h, f in self.fits_.items():
            out.update({f"{term}_h{h}": float(c) for term, c in f.result.params.items()})
            out[f"floor_h{h}"] = f.floor
        return out


def default_models(day_count: float = DAY_COUNT, ewma_lambda: float = 0.94) -> list:
    """The frozen model list (COMB is added afterwards from the table)."""
    return [GarchModel(), GjrTModel(), EwmaModel(ewma_lambda), Hv20Model(), VixOnlyModel(day_count),
            HarModel(False, day_count), HarModel(True, day_count)]


class RangeHarModel(HarModel):
    """Exploratory: HAR / HAR-VIX using range estimator `measure` ('P', 'GK', 'RS') to forecast mean r2."""

    def __init__(self, measure: str, with_vix: bool, day_count: float = DAY_COUNT):
        super().__init__(with_vix=with_vix, day_count=day_count)
        self.measure = measure
        self.name = f"HAR-{measure}-VIX" if with_vix else f"HAR-{measure}"

    def _features(self, data):
        iv = implied_variance(data.vix_close, self.day_count) if self.with_vix else None
        return regressors(har_components(data[self.measure]), iv)

    def fit(self, data, horizons):
        x = self._features(data)
        self.fits_ = {}
        for h in horizons:
            y = har_target(data.r2, h)
            ok = x.notna().all(axis=1) & y.notna()
            fit = fit_har(self.name, self.measure, h, x[ok], y[ok], self.with_vix)
            r2_m = data.r2.rolling(22).mean()
            fit.floor = float(r2_m.loc[ok].min())
            self.fits_[h] = fit


def exploratory_range_models(day_count: float = DAY_COUNT) -> list:
    """Exploratory range-based HAR and HAR-VIX models (not in the frozen Week 4 list)."""
    return [RangeHarModel(m, v, day_count) for m in ("P", "GK", "RS") for v in (False, True)]
