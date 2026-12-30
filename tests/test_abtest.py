import sys
from pathlib import Path

import numpy as np
import pytest
from statsmodels.stats.proportion import proportions_ztest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import abtest as T  # noqa: E402


def test_ztest_matches_statsmodels():
    r = T.two_prop_ztest(200, 1000, 240, 1000)
    z, p = proportions_ztest([240, 200], [1000, 1000])
    assert r.z == pytest.approx(z, rel=1e-9)
    assert r.p_value == pytest.approx(p, rel=1e-9)
    assert r.ci_low < r.abs_diff < r.ci_high


def test_srm_flags_broken_split_only():
    assert not T.srm_check(5000, 5050)["srm_detected"]
    assert T.srm_check(5000, 5600)["srm_detected"]


def test_sample_size_known_value():
    # 10% -> 12% at alpha 0.05, power 0.8 needs about 3,840 per arm
    n = T.sample_size_two_prop(0.10, 0.02)
    assert 3700 < n < 4000


def test_power_and_mde_are_consistent():
    n = T.sample_size_two_prop(0.2, 0.01)
    assert T.achieved_power(0.2, 0.01, n) == pytest.approx(0.8, abs=0.02)
    assert T.minimum_detectable_effect(0.2, n) == pytest.approx(0.01, rel=0.05)


def test_cuped_reduces_variance_without_bias():
    s = T.simulate_experiment(40_000, effect=0.5, seed=1)
    c = T.cuped(s["post"], s["pre"])
    g = s["group"] == 1
    raw = T.welch_ttest(s["post"][~g], s["post"][g])
    adj = T.welch_ttest(c["y_adj"][~g], c["y_adj"][g])
    assert c["variance_reduction"] > 0.5
    assert adj["se"] < raw["se"]
    assert adj["ci_low"] < 0.5 < adj["ci_high"]


def test_bayes_prob_direction():
    assert T.bayes_prob_b_better(100, 1000, 150, 1000)["prob_b_better"] > 0.99
    assert T.bayes_prob_b_better(150, 1000, 100, 1000)["prob_b_better"] < 0.01


def test_decision_rules():
    ok = T.srm_check(10000, 10000)
    win = T.two_prop_ztest(1000, 10000, 1200, 10000)
    lose = T.two_prop_ztest(1200, 10000, 1000, 10000)
    flat = T.two_prop_ztest(1000, 10000, 1010, 10000)
    assert T.decide(ok, win)["verdict"] == "Ship B"
    assert T.decide(ok, lose)["verdict"].startswith("Keep A")
    assert T.decide(ok, flat)["verdict"].startswith("No clear winner")
    assert T.decide(T.srm_check(10000, 11000), win)["verdict"] == "Don't trust this test"


def test_bootstrap_ci_matches_normal_theory():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 3000), rng.normal(0.2, 1, 3000)
    r = T.bootstrap_diff(a, b, n_boot=1000)
    se = np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
    assert r["ci_low"] < r["diff"] < r["ci_high"]
    # percentile CI width should be close to the normal-theory width (2 * 1.96 * SE)
    assert (r["ci_high"] - r["ci_low"]) == pytest.approx(2 * 1.96 * se, rel=0.15)
