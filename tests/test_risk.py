"""Week 6: VaR / ES, FHS and backtests, mostly on synthetic data with known answers."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src import risk


# ----------------------------------------------------------------------- quantiles and tail expectations
def test_normal_var_es_known_values():
    q, es = risk.normal_tail(0.01)
    assert q == pytest.approx(-2.3263479, abs=1e-6) and es == pytest.approx(-2.6652142, abs=1e-6)
    q5, es5 = risk.normal_tail(0.05)
    assert q5 == pytest.approx(-1.6448536, abs=1e-6) and es5 == pytest.approx(-2.0627128, abs=1e-6)


def test_student_t_unit_variance_normalisation_and_tail_by_simulation():
    nu = 5.0
    q, es = risk.student_t_tail(0.01, nu)
    x = stats.t.rvs(nu, size=4_000_000, random_state=1) * np.sqrt((nu - 2) / nu)
    assert x.var() == pytest.approx(1.0, rel=0.02)              # the scaled t has unit variance
    assert q == pytest.approx(np.quantile(x, 0.01), abs=0.03)
    assert es == pytest.approx(x[x <= np.quantile(x, 0.01)].mean(), abs=0.06)
    assert q == pytest.approx(-2.6064, abs=1e-3)               # t5 1% quantile -3.3649 x sqrt(3/5)


def test_student_t_tends_to_normal_and_is_fatter_in_the_tail_for_es():
    q, es = risk.student_t_tail(0.01, 1e6)
    qn, esn = risk.normal_tail(0.01)
    assert q == pytest.approx(qn, abs=1e-3) and es == pytest.approx(esn, abs=1e-3)
    assert risk.student_t_tail(0.01, 5)[1] < esn               # fat tails: deeper expected shortfall at 1%


def test_student_t_requires_nu_above_two_and_accepts_arrays():
    with pytest.raises(ValueError):
        risk.student_t_tail(0.05, 2.0)
    q, es = risk.student_t_tail(0.05, np.array([5.0, 8.0, 30.0]))
    assert q.shape == es.shape == (3,) and (es < q).all()      # ES is always beyond the quantile


def test_var_es_formula_with_mean_and_variance():
    var, es = risk.var_es(-2.0, -2.5, 0.0004, mu=0.001)        # sigma = 0.02
    assert var == pytest.approx(-(0.001 - 2.0 * 0.02)) and es == pytest.approx(-(0.001 - 2.5 * 0.02))
    assert es > var > 0


# ------------------------------------------------------------------------------------------------- FHS
def test_standardisation_and_scale_invariance():
    r = pd.Series([0.02, -0.01, 0.03]); h = pd.Series([0.0001, 0.0004, 0.0009])
    assert risk.standardised_residuals(r, h).tolist() == pytest.approx([2.0, -0.5, 1.0])
    with pytest.raises(ValueError):
        risk.standardised_residuals(r, pd.Series([1.0, 0.0, 1.0]))


def test_fhs_tail_on_a_known_sample():
    z = np.arange(1, 101) - 50.5                               # -49.5 ... 49.5, 100 points
    q, es = risk.fhs_tail(z, 0.05)
    assert q == pytest.approx(np.quantile(z, 0.05))
    assert es == pytest.approx(z[z <= q].mean()) and es < q
    assert risk.fhs_tail(3 * z, 0.05)[0] == pytest.approx(3 * q)    # equivariant to scale


def test_fhs_recovers_the_normal_tail_from_a_large_normal_sample():
    z = np.random.default_rng(0).standard_normal(400_000)
    q, es = risk.fhs_tail(z, 0.01)
    assert q == pytest.approx(-2.326, abs=0.03) and es == pytest.approx(-2.665, abs=0.04)


def test_expanding_fhs_uses_only_earlier_residuals():
    rng = np.random.default_rng(1)
    z = pd.Series(rng.standard_normal(600), index=pd.date_range("2020-01-01", periods=600))
    base = risk.expanding_fhs_tail(z, 0.05, n_seed_min=250)
    assert base.q_z.iloc[:250].isna().all() and base.pool_n.iloc[300] == 300
    t = 400
    z2 = z.copy()
    z2.iloc[t:] = 1e3 * rng.standard_normal(200) - 50          # wreck every residual from position t onwards
    alt = risk.expanding_fhs_tail(z2, 0.05, n_seed_min=250)
    pd.testing.assert_frame_equal(base.iloc[: t + 1], alt.iloc[: t + 1])   # row t uses residuals before t only
    assert not np.isclose(base.q_z.iloc[t + 5], alt.q_z.iloc[t + 5])
    assert base.q_z.iloc[300] == pytest.approx(np.quantile(z.iloc[:300], 0.05))


# ----------------------------------------------------------------------------------------- Kupiec
def _kupiec_direct(n, x, p):
    pi = x / n
    l0 = (n - x) * np.log(1 - p) + (x * np.log(p) if x else 0.0)
    l1 = ((n - x) * np.log(1 - pi) if x < n else 0.0) + (x * np.log(pi) if x else 0.0)
    return -2 * (l0 - l1)


@pytest.mark.parametrize("n,x,p", [(250, 6, 0.01), (1965, 34, 0.01), (1965, 96, 0.05), (500, 40, 0.05)])
def test_kupiec_matches_direct_formula(n, x, p):
    hits = np.zeros(n, int); hits[:x] = 1
    out = risk.kupiec_uc(hits, p)
    assert out["LR_uc"] == pytest.approx(_kupiec_direct(n, x, p), rel=1e-9)
    assert out["p_uc"] == pytest.approx(stats.chi2.sf(out["LR_uc"], 1))
    assert out["expected"] == pytest.approx(n * p) and out["rate"] == pytest.approx(x / n)


def test_kupiec_zero_exceptions_and_exact_coverage_and_all_hits():
    z = risk.kupiec_uc(np.zeros(250, int), 0.01)
    assert z["LR_uc"] == pytest.approx(-2 * 250 * np.log(0.99)) and np.isfinite(z["p_uc"]) and z["p_uc"] < 0.2
    e = np.zeros(1000, int); e[:10] = 1
    assert risk.kupiec_uc(e, 0.01)["LR_uc"] == pytest.approx(0.0, abs=1e-9) and risk.kupiec_uc(e, 0.01)["p_uc"] == pytest.approx(1.0)
    a = risk.kupiec_uc(np.ones(5, int), 0.05)
    assert np.isfinite(a["LR_uc"]) and a["p_uc"] < 1e-4


def test_kupiec_size_is_close_to_nominal_under_the_null():
    rng = np.random.default_rng(5)
    rej = np.mean([risk.kupiec_uc(rng.random(2000) < 0.05, 0.05)["p_uc"] < 0.05 for _ in range(1500)])
    assert 0.02 < rej < 0.09                                    # discrete statistic: roughly 5%


# ------------------------------------------------------------------------------------ Christoffersen
def test_transition_counts_by_hand():
    hits = [0, 0, 1, 1, 0, 1, 0, 0]
    # consecutive pairs: 00, 01, 11, 10, 01, 10, 00  ->  n00=2, n01=2, n10=2, n11=1
    assert risk.transition_counts(hits) == (2, 2, 2, 1)


def test_christoffersen_matches_direct_formula():
    hits = np.array([0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0])
    n00, n01, n10, n11 = risk.transition_counts(hits)
    p01, p11, p = n01 / (n00 + n01), n11 / (n10 + n11), (n01 + n11) / (n00 + n01 + n10 + n11)
    l0 = (n00 + n10) * np.log(1 - p) + (n01 + n11) * np.log(p)
    l1 = n00 * np.log(1 - p01) + n01 * np.log(p01) + n10 * np.log(1 - p11) + n11 * np.log(p11)
    out = risk.christoffersen_ind(hits)
    assert out["LR_ind"] == pytest.approx(-2 * (l0 - l1), rel=1e-9)
    assert out["pi01"] == pytest.approx(p01) and out["pi11"] == pytest.approx(p11)
    assert out["p_ind"] == pytest.approx(stats.chi2.sf(out["LR_ind"], 1))


def test_christoffersen_detects_clustering_and_not_spread_out_hits():
    spread = np.zeros(1000, int); spread[::20] = 1              # 5%, never two in a row
    cluster = np.zeros(1000, int)
    for s in range(0, 1000, 200):
        cluster[s:s + 10] = 1                                   # same 5% but in bursts of 10
    assert risk.kupiec_uc(spread, 0.05)["LR_uc"] == pytest.approx(risk.kupiec_uc(cluster, 0.05)["LR_uc"])
    assert risk.christoffersen_ind(cluster)["p_ind"] < 1e-6
    iid = (np.random.default_rng(4).random(1000) < 0.05).astype(int)
    assert risk.christoffersen_ind(iid)["p_ind"] > 0.05
    # perfectly regular spacing is also dependence (pi11 = 0 against pi = 5%): the Markov test flags it, as it should
    assert risk.christoffersen_ind(spread)["pi11"] == 0.0 and risk.christoffersen_ind(spread)["p_ind"] < 0.05


def test_christoffersen_edge_cases_no_hits_and_all_hits():
    none = risk.christoffersen_ind(np.zeros(100, int))
    assert none["LR_ind"] == 0.0 and none["p_ind"] == 1.0 and not none["ind_testable"]
    allh = risk.christoffersen_ind(np.ones(30, int))
    assert allh["LR_ind"] == 0.0 and not allh["ind_testable"] and allh["pi11"] == 1.0
    one = risk.christoffersen_ind(np.r_[np.zeros(50, int), 1, np.zeros(50, int)])      # n11 = 0 but testable
    assert one["n11"] == 0 and one["pi11"] == 0.0 and np.isfinite(one["LR_ind"]) and one["ind_testable"]


def test_conditional_coverage_is_the_sum_with_two_degrees_of_freedom():
    rng = np.random.default_rng(2)
    hits = (rng.random(800) < 0.04).astype(int)
    out = risk.conditional_coverage(hits, 0.05)
    assert out["LR_cc"] == pytest.approx(out["LR_uc"] + out["LR_ind"])
    assert out["p_cc"] == pytest.approx(stats.chi2.sf(out["LR_cc"], 2))
    assert out["p_cc"] <= max(out["p_uc"], out["p_ind"]) + 1e-12 or out["LR_cc"] >= max(out["LR_uc"], out["LR_ind"])


def test_hit_sequence_is_strict():
    r = np.array([-0.03, -0.02, -0.01, 0.01]); var = np.array([0.02, 0.02, 0.02, 0.02])
    assert risk.hit_sequence(r, var).tolist() == [1, 0, 0, 0]  # r = -VaR is not an exception


# --------------------------------------------------------------------------------------------- ES test
def _simulate(scale_es=1.0, n=40_000, p=0.05, seed=0):
    rng = np.random.default_rng(seed)
    sigma = np.full(n, 0.01)
    r = rng.standard_normal(n) * sigma
    q, es = risk.normal_tail(p)
    return r, -q * sigma, -es * sigma * scale_es, sigma


def test_es_bootstrap_accepts_correct_es_and_rejects_understated_es():
    r, var, es, s = _simulate(1.0)
    ok = risk.es_residual_bootstrap(r, var, es, s, n_boot=4000, seed=1)
    assert ok["n_exceed"] > 1500 and ok["p_es_one_sided"] > 0.01
    r, var, es, s = _simulate(0.85)                             # ES 15% too small
    bad = risk.es_residual_bootstrap(r, var, es, s, n_boot=4000, seed=1)
    assert bad["es_mean_resid"] > 0 and bad["p_es_one_sided"] < 0.001   # losses beyond VaR exceed the predicted ES


def test_es_bootstrap_sign_convention_and_overstated_es_is_not_rejected_one_sided():
    r, var, es, s = _simulate(1.3)
    out = risk.es_residual_bootstrap(r, var, es, s, n_boot=2000, seed=1)
    assert out["es_mean_resid"] < 0 and out["p_es_one_sided"] > 0.99 and out["p_es_two_sided"] < 0.01
    assert out["mean_realised_tail_loss"] < out["mean_predicted_es_on_exceed"]


def test_es_bootstrap_is_reproducible_and_handles_too_few_exceptions():
    r, var, es, s = _simulate(1.0, n=3000, p=0.01)
    a = risk.es_residual_bootstrap(r, var, es, s, n_boot=500, seed=3)
    b = risk.es_residual_bootstrap(r, var, es, s, n_boot=500, seed=3)
    assert a["p_es_one_sided"] == b["p_es_one_sided"]
    few = risk.es_residual_bootstrap(np.array([-0.05, 0.0, 0.0, 0.0]), np.full(4, 0.02), np.full(4, 0.03), np.full(4, 0.01))
    assert few["n_exceed"] == 1 and np.isnan(few["p_es_one_sided"]) and "fewer than" in few["es_note"]
    none = risk.es_residual_bootstrap(np.zeros(10), np.full(10, 0.02), np.full(10, 0.03), np.full(10, 0.01))
    assert none["n_exceed"] == 0 and np.isnan(none["mean_realised_tail_loss"])


def test_tick_loss_is_non_negative_and_minimised_at_the_true_quantile():
    r = np.random.default_rng(0).standard_normal(200_000)
    q = np.quantile(r, 0.05)
    at = risk.tick_loss(r, np.full(r.size, -q), 0.05).mean()
    assert (risk.tick_loss(r, np.full(r.size, -q), 0.05) >= 0).all()
    for shift in (-0.3, 0.3):
        assert risk.tick_loss(r, np.full(r.size, -(q + shift)), 0.05).mean() > at
