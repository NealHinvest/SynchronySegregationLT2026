"""
Simulation-based power analysis
Project: Synchrony and Segregation as Regimes of Social Interaction
Primary hypotheses: within-dyad contrast in coupling organisation between
social and personal identity segments.

Requires: numpy, scipy.  Run: python3 power_simulation.py
Re-parameterise n_seg, rho and p_social from pilot data before submission.
"""
import numpy as np, math
from scipy import stats, signal

rng = np.random.default_rng(20260819)   # fixed seed for reproducibility


def sim_power(d, n_dyads=43, n_seg=26, icc=0.20, rho=0.30, p_social=0.5,
              nsim=4000, alpha=0.05, rng=rng):
    """
    Monte Carlo power for the within-dyad social vs personal contrast.

    d         standardised mean difference, expressed relative to the
              within-dyad residual SD (residual SD fixed at 1)
    n_dyads   number of dyads contributing analysable data
    n_seg     number of identity segments per dyad
    icc       dyad-level intraclass correlation (included for completeness;
              cancels in a within-dyad contrast)
    rho       AR(1) autocorrelation between successive segment means
    p_social  proportion of segments coded as social identity

    Analysis simulated: two-stage summary statistic. Per dyad, mean of social
    segments minus mean of personal segments; one-sample t-test across dyads.
    """
    sd_r = 1.0
    sd_dyad = math.sqrt(icc / (1 - icc)) * sd_r

    # AR(1) residuals, marginal SD = sd_r, shape (nsim, n_dyads, n_seg)
    w = rng.normal(0, sd_r * math.sqrt(1 - rho**2), size=(nsim, n_dyads, n_seg))
    w[:, :, 0] = rng.normal(0, sd_r, size=(nsim, n_dyads))
    e = signal.lfilter([1.0], [1.0, -rho], w, axis=2)

    u = rng.normal(0, sd_dyad, size=(nsim, n_dyads, 1))      # dyad intercept
    lab = rng.random((nsim, n_dyads, n_seg)) < p_social       # identity label
    y = u + e + d * lab

    n_s, n_p = lab.sum(2), (~lab).sum(2)
    ok = (n_s > 0) & (n_p > 0)
    m_s = np.where(lab, y, 0).sum(2) / np.maximum(n_s, 1)
    m_p = np.where(~lab, y, 0).sum(2) / np.maximum(n_p, 1)
    diff = np.where(ok, m_s - m_p, np.nan)

    m = np.nanmean(diff, axis=1)
    s = np.nanstd(diff, axis=1, ddof=1)
    t = m / (s / math.sqrt(n_dyads))
    crit = stats.t.ppf(1 - alpha / 2, n_dyads - 1)
    return float(np.mean(np.abs(t) > crit))


def d_at_power(target=0.80, nsim=1500, **kw):
    """Bisection search for the smallest d reaching `target` power."""
    lo, hi = 0.01, 1.5
    for _ in range(22):
        mid = (lo + hi) / 2
        if sim_power(mid, nsim=nsim, **kw) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def r_at_power(N, power=0.80, alpha=0.05):
    """Closed-form detectable correlation (Fisher z) for between-dyad tests."""
    return math.tanh((stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power))
                     / math.sqrt(N - 3))


if __name__ == "__main__":
    print("PRIMARY WITHIN-DYAD CONTRAST  (43 analysable dyads, rho = 0.30)\n")
    print(f"{'scenario':40} {'segs/dyad':>10} {'d(80%)':>8} {'power d=.30':>12}")
    for name, ns in [("Electrophysiological, dense segmentation", 40),
                     ("Electrophysiological, expected", 26),
                     ("Electrophysiological, conservative", 20),
                     ("Haemodynamic, segments >30 s only", 13),
                     ("Haemodynamic, pessimistic", 8)]:
        print(f"{name:40} {ns:>10} {d_at_power(n_seg=ns):>8.2f} "
              f"{sim_power(0.30, n_seg=ns, nsim=6000):>12.2f}")

    print("\nICC has no effect on a within-dyad contrast:")
    for icc in (0.05, 0.20, 0.40):
        print(f"  ICC = {icc:.2f}   power at d = 0.25: "
              f"{sim_power(0.25, icc=icc, nsim=4000):.3f}")

    print("\nSensitivity to identity-state imbalance (26 segments):")
    for p in (0.50, 0.40, 0.30, 0.25):
        print(f"  {p:.0%} social: d(80%) = {d_at_power(p_social=p):.2f}")

    print("\nSensitivity to attrition (26 segments):")
    for n in (35, 43, 50):
        print(f"  {n} analysable dyads: d(80%) = {d_at_power(n_dyads=n):.2f}")

    print("\nBETWEEN-DYAD CORRELATIONS (H7):")
    for N in (35, 43, 50):
        print(f"  N = {N}: detectable r at 80% power = {r_at_power(N):.3f}")
