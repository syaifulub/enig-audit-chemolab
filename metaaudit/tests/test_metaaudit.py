import numpy as np
import pytest

from metaaudit import ConformalAudit, SubsetProblem, exact_front, knee, residual_permutation_test


def _sensor_like(n, rng):
    """Two electrode areas with different effects on three responses; a swap exchanges them."""
    Z = rng.uniform(0, 1, (n, 2))
    B = np.array([[0.0, 0.0, 0.0], [2.0, 0.2, 1.0], [0.1, 1.5, -0.5]])
    Y = np.c_[np.ones(n), Z] @ B + 0.1 * rng.standard_normal((n, 3))
    return Z, Y


swap = lambda Z: Z[:, ::-1]


def test_false_alarm_rate_is_controlled():
    rng = np.random.default_rng(1); fa = []
    for r in range(200):
        Z, Y = _sensor_like(100, rng)
        a = ConformalAudit(corrections=[swap], alpha=0.1, seed=r).fit(Z[:50], Y[:50])
        fa.append(a.flag(Z[50:], Y[50:]).mean())
    assert np.mean(fa) <= 0.1 + 0.02


def test_counterfactual_detects_swaps():
    rng = np.random.default_rng(2); Z, Y = _sensor_like(200, rng)
    Za = Z[100:].copy(); bad = np.zeros(100, bool); bad[:20] = True; Za[bad] = Za[bad][:, ::-1]
    a = ConformalAudit(corrections=[swap]).fit(Z[:100], Y[:100])
    d, s = a.scores(Za, Y[100:])
    assert s[bad].mean() > s[~bad].mean()
    assert a.flag(Za, Y[100:])[bad].mean() > 0.5


def test_mondrian_thresholds():
    rng = np.random.default_rng(3); Z, Y = _sensor_like(120, rng); g = np.tile([0, 1], 60)
    a = ConformalAudit(corrections=[swap]).fit(Z[:60], Y[:60], mondrian=g[:60])
    assert set(a.tau_) == {0, 1}
    assert a.flag(Z[60:], Y[60:], mondrian=g[60:]).shape == (60,)


def test_contributions_point_to_wrong_covariate():
    rng = np.random.default_rng(4); Z, Y = _sensor_like(300, rng)
    Za = Z[150:].copy(); Za[:, 0] *= 3.0          # unit error in covariate 0
    a = ConformalAudit().fit(Z[:150], Y[:150])
    assert np.argmax(a.contributions(Za, Y[150:])) == 0


def test_residual_permutation_test():
    rng = np.random.default_rng(5); Z, Y = _sensor_like(120, rng)
    _, p_clean = residual_permutation_test(Z[:60], Y[:60], Z[60:], Y[60:], n_perm=199, seed=0)
    Za = Z[60:].copy(); Za[:30] = Za[:30][:, ::-1]
    _, p_bad = residual_permutation_test(Z[:60], Y[:60], Za, Y[60:], n_perm=199, seed=0)
    assert p_bad < 0.05 and p_clean > 0.05


def _two_campaigns(rng, n=120, p=6):
    X = rng.standard_normal((n, p)); camp = np.r_[np.zeros(n // 2, int), np.ones(n // 2, int)]
    beta = np.array([1.0, -0.5, 0.3, 0, 0, 0])
    y = X @ beta + np.where(camp == 1, 0.8 * X[:, 3], 0) + 0.1 * rng.standard_normal(n)
    return X, y, camp


def test_f2_range_and_invariance():
    rng = np.random.default_rng(6); X, y, camp = _two_campaigns(rng)
    P = SubsetProblem(X, y, camp)
    m = np.array([1, 1, 0, 1, 0, 0], bool)
    f1, f2, f3 = P.evaluate(m)
    assert 0 <= f2 <= 1 and f3 == 0.5
    # invariance to campaign-specific positive gain and offset of the target
    y2 = np.where(camp == 1, 3.0 * y + 5.0, y)
    assert P.evaluate(m)[1] == pytest.approx(SubsetProblem(X, y2, camp).evaluate(m)[1], abs=1e-6)
    # single variables: f2 is a multiple of 1/k
    f2s = P.evaluate(np.eye(6, dtype=bool)[0])[1]
    assert (f2s * P.k) == pytest.approx(round(f2s * P.k), abs=1e-9)


def test_exact_front_matches_brute_force():
    rng = np.random.default_rng(7); X, y, camp = _two_campaigns(rng)
    P = SubsetProblem(X, y, camp)
    D = exact_front(P)
    assert len(D) == 2 ** 6 - 1
    F = D[["f1", "f2", "f3"]].values
    nd = np.array([not np.any(np.all(F <= F[i], 1) & np.any(F < F[i], 1)) for i in range(len(F))])
    assert set(np.where(nd)[0]) == set(np.where(D.on_front.values == 1)[0])
    # batched evaluation agrees with single evaluation
    row = D.iloc[17]; m = np.array([(int(row["mask"]) >> j) & 1 for j in range(6)], bool)
    assert P.evaluate(m)[0] == pytest.approx(row.f1) and P.evaluate(m)[1] == pytest.approx(row.f2, abs=1e-9)
    assert knee(D[D.on_front == 1]).on_front == 1


# ----------------------------------------------------------------------------- calibration direction
from metaaudit import CalibrationAudit, PLS, PRM, conformal_flags, robust_pooled_scores


def _spectra_like(n, rng):
    """Metadata (two reference values and an instrument indicator) and ten signals that predict them precisely;
    the instrument adds an offset to the signals."""
    ref = rng.uniform(0, 1, (n, 2)); inst = rng.integers(0, 2, n).astype(float)
    L = rng.standard_normal((2, 10))
    X = ref @ L + 0.5 * inst[:, None] + 0.02 * rng.standard_normal((n, 10))
    return X, np.c_[ref, inst]


flip_inst = lambda Z: np.c_[Z[:, :2], 1 - Z[:, 2]]


def test_pls_and_prm_recover_linear_relation():
    rng = np.random.default_rng(8); X, Z = _spectra_like(200, rng)
    for m in (PLS(4), PRM(4)):
        pred = m.fit(np.c_[X, Z[:, 2]], Z[:, :2]).predict(np.c_[X, Z[:, 2]])
        assert np.sqrt(((pred - Z[:, :2]) ** 2).mean()) < 0.05


def test_calibration_audit_controls_false_alarms_and_detects_mixups():
    rng = np.random.default_rng(9); fa, se = [], []
    for r in range(60):
        X, Z = _spectra_like(160, rng)
        Za = Z[80:].copy(); bad = np.zeros(80, bool); bad[:8] = True
        Za[bad, :2] = Za[bad, :2][np.r_[1:8, 0]]                       # mix-up of reference values
        a = CalibrationAudit(n_components=4, predictor_cols=[2], corrections=[flip_inst], alpha=0.1, seed=r).fit(X[:80], Z[:80])
        f = a.flag(X[80:], Za); fa.append(f[~bad].mean()); se.append(f[bad].mean())
    assert np.mean(fa) <= 0.12 and np.mean(se) > 0.8


def test_calibration_audit_counterfactual_detects_instrument_swaps():
    rng = np.random.default_rng(10); X, Z = _spectra_like(200, rng)
    Za = Z[100:].copy(); bad = np.zeros(100, bool); bad[:10] = True; Za[bad, 2] = 1 - Za[bad, 2]
    a = CalibrationAudit(n_components=4, predictor_cols=[2], corrections=[flip_inst]).fit(X[:100], Z[:100], mondrian=Z[:100, 2])
    d, s = a.scores(X[100:], Za)
    assert s[bad].mean() > s[~bad].mean()
    assert a.flag(X[100:], Za, mondrian=Za[:, 2])[bad].mean() > 0.5


def test_robust_pooled_scores_with_conformal_limit():
    rng = np.random.default_rng(11); fa = []
    for r in range(40):
        X, Z = _spectra_like(160, rng)
        sc = robust_pooled_scores(X, Z, n_components=4, predictor_cols=[2])
        fa.append(conformal_flags(sc[:80], sc[80:], alpha=0.1).mean())
    assert np.mean(fa) <= 0.14


def test_f2_three_campaigns_and_centring():
    rng = np.random.default_rng(12); X, y, camp = _two_campaigns(rng, n=180)
    camp3 = np.r_[np.zeros(60, int), np.ones(60, int), 2 * np.ones(60, int)]
    P3 = SubsetProblem(X, y, camp3); m = np.array([1, 1, 0, 1, 0, 0], bool)
    f1, f2, _ = P3.evaluate(m)
    assert 0 <= f2 <= 1
    # equals the mean of the three pairwise two-campaign values
    prof = P3.importance_profiles(m)
    pairwise = [0.5 * np.abs(prof[:, a] - prof[:, b]).sum(1).mean() for a, b in [(0, 1), (0, 2), (1, 2)]]
    assert f2 == pytest.approx(np.mean(pairwise))
    # batched enumeration agrees with single evaluation
    C, e1, e2 = P3.enumerate_size(3)
    j = int(np.where((C == [0, 1, 3]).all(1))[0][0])
    assert e1[j] == pytest.approx(f1) and e2[j] == pytest.approx(f2, abs=1e-9)
    # centring changes f1 only; f2 is unchanged
    Xs = X + np.where(camp3[:, None] == 2, 5.0, 0.0)
    Pc = SubsetProblem(Xs, y, camp3, centred=True)
    assert Pc.evaluate(m)[1] == pytest.approx(SubsetProblem(Xs, y, camp3).evaluate(m)[1], abs=1e-9)
