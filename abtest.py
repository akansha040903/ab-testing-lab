"""Statistics for A/B tests: sample-ratio check, frequentist and Bayesian tests,
bootstrap intervals, power analysis, CUPED and a ship / don't-ship decision."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy import stats


# ---------- sample ratio mismatch ----------
def srm_check(n_a: int, n_b: int, expected_share_a: float = 0.5) -> dict:
    """Chi-square goodness-of-fit test: did traffic split the way it was designed to?
    A tiny p-value (below 0.001 by convention) means the randomization is broken
    and the results should not be trusted."""
    total = n_a + n_b
    expected = [total * expected_share_a, total * (1 - expected_share_a)]
    chi2, p = stats.chisquare([n_a, n_b], f_exp=expected)
    return {"n_a": n_a, "n_b": n_b, "share_a": n_a / total, "chi2": float(chi2),
            "p_value": float(p), "srm_detected": bool(p < 0.001)}


# ---------- conversion-rate (binary) metrics ----------
@dataclass
class PropResult:
    rate_a: float
    rate_b: float
    abs_diff: float          # rate_b - rate_a
    rel_lift: float          # abs_diff / rate_a
    ci_low: float            # 95% CI for abs_diff
    ci_high: float
    z: float
    p_value: float

    def as_dict(self) -> dict:
        return asdict(self)


def two_prop_ztest(x_a: int, n_a: int, x_b: int, n_b: int, alpha: float = 0.05) -> PropResult:
    """Two-sided two-proportion z-test (pooled SE for the test, unpooled SE for the CI)."""
    p_a, p_b = x_a / n_a, x_b / n_b
    diff = p_b - p_a
    p_pool = (x_a + x_b) / (n_a + n_b)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    z = diff / se_pool
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    se = np.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    zc = stats.norm.ppf(1 - alpha / 2)
    return PropResult(p_a, p_b, diff, diff / p_a if p_a else np.nan,
                      diff - zc * se, diff + zc * se, float(z), float(p))


def bayes_prob_b_better(x_a: int, n_a: int, x_b: int, n_b: int,
                        draws: int = 200_000, seed: int = 0) -> dict:
    """Beta(1,1) priors; returns P(rate_B > rate_A) and the expected loss of choosing each arm."""
    rng = np.random.default_rng(seed)
    a = rng.beta(1 + x_a, 1 + n_a - x_a, draws)
    b = rng.beta(1 + x_b, 1 + n_b - x_b, draws)
    return {"prob_b_better": float((b > a).mean()),
            "expected_loss_choose_b": float(np.maximum(a - b, 0).mean()),
            "expected_loss_choose_a": float(np.maximum(b - a, 0).mean())}


def bootstrap_diff(a: np.ndarray, b: np.ndarray, stat=np.mean, n_boot: int = 2000,
                   alpha: float = 0.05, seed: int = 0) -> dict:
    """Percentile bootstrap CI for stat(b) - stat(a). Works for any metric, including skewed ones."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = stat(rng.choice(b, b.size)) - stat(rng.choice(a, a.size))
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(stat(b) - stat(a)), "ci_low": float(lo), "ci_high": float(hi),
            "share_below_zero": float((diffs < 0).mean())}


def mann_whitney(a: np.ndarray, b: np.ndarray) -> dict:
    """Rank-based test for skewed metrics such as rounds played."""
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {"u": float(u), "p_value": float(p)}


# ---------- power analysis ----------
def sample_size_two_prop(base_rate: float, mde_abs: float, alpha: float = 0.05,
                         power: float = 0.8) -> int:
    """Users needed PER ARM to detect an absolute change of mde_abs in a conversion rate."""
    p1, p2 = base_rate, base_rate + mde_abs
    if not (0 < p1 < 1 and 0 < p2 < 1) or mde_abs == 0:
        raise ValueError("rates must stay between 0 and 1 and the effect must be non-zero")
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    p_bar = (p1 + p2) / 2
    n = ((za * np.sqrt(2 * p_bar * (1 - p_bar)) + zb * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
         / (p2 - p1) ** 2)
    return int(np.ceil(n))


def minimum_detectable_effect(base_rate: float, n_per_arm: int, alpha: float = 0.05,
                              power: float = 0.8) -> float:
    """Smallest absolute change detectable with n_per_arm users (normal approximation)."""
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    return float((za + zb) * np.sqrt(2 * base_rate * (1 - base_rate) / n_per_arm))


def achieved_power(base_rate: float, mde_abs: float, n_per_arm: int, alpha: float = 0.05) -> float:
    p1, p2 = base_rate, base_rate + mde_abs
    se = np.sqrt(p1 * (1 - p1) / n_per_arm + p2 * (1 - p2) / n_per_arm)
    za = stats.norm.ppf(1 - alpha / 2)
    return float(stats.norm.cdf(abs(mde_abs) / se - za))


# ---------- CUPED ----------
def cuped(y: np.ndarray, x: np.ndarray) -> dict:
    """CUPED (Deng et al., 2013): y_adj = y - theta * (x - mean(x)), theta = cov(y, x) / var(x).
    x is a pre-experiment covariate (e.g. last month's spend). Returns adjusted values and the
    variance reduction, which shrinks confidence intervals without biasing the estimate."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    theta = np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1)
    y_adj = y - theta * (x - x.mean())
    reduction = 1 - np.var(y_adj, ddof=1) / np.var(y, ddof=1)
    return {"theta": float(theta), "y_adj": y_adj, "variance_reduction": float(reduction)}


def welch_ttest(a: np.ndarray, b: np.ndarray, alpha: float = 0.05) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    t, p = stats.ttest_ind(b, a, equal_var=False)
    diff = b.mean() - a.mean()
    se = np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
    zc = stats.norm.ppf(1 - alpha / 2)
    return {"diff": float(diff), "ci_low": float(diff - zc * se), "ci_high": float(diff + zc * se),
            "se": float(se), "t": float(t), "p_value": float(p)}


def simulate_experiment(n: int = 20_000, effect: float = 0.5, seed: int = 7) -> dict:
    """Synthetic experiment with a pre-period covariate, used to demonstrate CUPED.
    Spend this month depends strongly on spend last month; treatment adds `effect` dollars."""
    rng = np.random.default_rng(seed)
    pre = rng.gamma(2.0, 10.0, n)
    group = rng.integers(0, 2, n)
    post = 0.8 * pre + rng.normal(0, 6, n) + effect * group + 5
    return {"pre": pre, "post": post, "group": group}


# ---------- decision ----------
def decide(srm: dict, res: PropResult, higher_is_better: bool = True,
           practical_threshold: float = 0.0, alpha: float = 0.05) -> dict:
    """Turn the numbers into a recommendation with the reasons spelled out."""
    reasons = []
    if srm["srm_detected"]:
        return {"verdict": "Don't trust this test",
                "reasons": [f"Sample ratio mismatch (p = {srm['p_value']:.2g}); fix randomization and rerun."]}
    good = res.abs_diff > 0 if higher_is_better else res.abs_diff < 0
    significant = res.p_value < alpha
    excludes_zero = res.ci_low > 0 or res.ci_high < 0
    practical = abs(res.abs_diff) >= practical_threshold
    reasons.append(f"Variant B changes the metric by {res.abs_diff:+.2%} points "
                   f"({res.rel_lift:+.1%} relative), 95% CI {res.ci_low:+.2%} to {res.ci_high:+.2%}.")
    reasons.append(f"p-value = {res.p_value:.4f} ({'below' if significant else 'above'} alpha = {alpha}).")
    if significant and excludes_zero and good and practical:
        verdict = "Ship B"
    elif significant and excludes_zero and not good:
        verdict = "Keep A (B is worse)"
    elif significant and not practical:
        verdict = "No ship: real but too small to matter"
        reasons.append(f"The change is smaller than the {practical_threshold:.2%} points that would matter.")
    else:
        verdict = "No clear winner: keep A or collect more data"
    return {"verdict": verdict, "reasons": reasons}
