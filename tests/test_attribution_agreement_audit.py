"""Tests for attribution_agreement_audit: it must reproduce the case study's four rounds exactly and refuse bad input.

Run: python3 -B test_attribution_agreement_audit.py   (or pytest). The four-round reproduction takes about a minute."""
from conftest import load_study
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
inv = load_study()  # noqa: E402
import feature_importance_agreement as aaa  # noqa: E402

SHARED = ("rankdata", "spearman", "kendall_tau_b", "topk_jaccard", "chance_topk_jaccard", "within_cross_units",
          "signflip_pvalue", "correlation_groups", "group_importance", "rank_displacement", "verdict", "displaced",
          "wilson")


def _results():
    with open(os.path.join(HERE, "results.json")) as fh:
        return json.load(fh)


def _rerun_with_tool(rid):
    """Run one round of investigate.py with every shared function swapped for the tool's."""
    saved = {k: getattr(inv, k) for k in SHARED}
    try:
        for k in SHARED:
            setattr(inv, k, getattr(aaa, k))
        r = inv.ROUNDS[rid](np.random.default_rng([inv.SEED, int(rid[1])]))
    finally:
        for k, v in saved.items():
            setattr(inv, k, v)
    r = inv._clean(r)
    r.pop("seconds", None)
    return r


def _expected(rid):
    r = dict(_results()["results"][rid])
    r.pop("seconds", None)
    return r


def test_round1_reproduced():
    assert _rerun_with_tool("R1") == _expected("R1")


def test_round2_reproduced():
    assert _rerun_with_tool("R2") == _expected("R2")


def test_round3_reproduced():
    assert _rerun_with_tool("R3") == _expected("R3")


def test_round4_reproduced():
    assert _rerun_with_tool("R4") == _expected("R4")


def test_key_numbers():
    r = _results()["results"]
    assert r["R4"]["settings"]["linear_n1000"]["families_disagree"] == 0.0
    assert r["R4"]["settings"]["correlated_n1000"]["families_disagree"] == 0.0
    assert r["R4"]["settings"]["nonlin_s020_n1000"]["families_disagree"] > 0.5
    assert abs(r["R3"]["settings"]["nonlin_s020"]["r2_gap"]["mean"]) < 0.01


def test_code_hash_matches():
    import hashlib
    with open(os.path.join(HERE, "investigate.py"), "rb") as fh:
        assert hashlib.sha256(fh.read()).hexdigest() == _results()["code_sha256"]


def _ridge_families():
    def mk(fam):
        def fit(X, y):
            return inv.fit(X, y, fam, np.quantile(X, inv.KNOTS, axis=0).T)
        return fit, (lambda m, Xe, Zb: m.shap(Xe, Zb))
    return {"linear": mk("linear"), "pairwise": mk("pairwise")}


def test_end_to_end_missed_signal():
    rng = np.random.default_rng(5)
    S, f = inv.scenario("nonlinear", 1.0)
    X, y = inv.draw(rng, S, f, 1000)
    imps, phis = aaa.paired_refits(X, y, _ridge_families(), B=30, seed=2)
    rep = aaa.audit(imps["linear"], imps["pairwise"], X=X, phi_a=phis["linear"], phi_b=phis["pairwise"],
                    family_a="linear", family_b="pairwise")
    assert rep["verdict"] == "families disagree"
    assert set(rep["displaced"]) & {2, 3, 4}
    assert "VERDICT: families disagree" in rep.summary()


def test_end_to_end_no_missed_signal():
    rng = np.random.default_rng(6)
    S, f = inv.scenario("linear")
    X, y = inv.draw(rng, S, f, 1000)
    imps, phis = aaa.paired_refits(X, y, _ridge_families(), B=30, seed=3)
    rep = aaa.audit(imps["linear"], imps["pairwise"], X=X, phi_a=phis["linear"], phi_b=phis["pairwise"],
                    family_a="linear", family_b="pairwise", scores={"linear": 0.70, "pairwise": 0.70})
    assert rep["verdict"] == "consistent"
    assert rep["displaced"] == []
    assert any("weak evidence" in w for w in rep["warnings"])


def test_identical_families_agree():
    rng = np.random.default_rng(1)
    imp = np.abs(rng.normal(size=(30, 6))) + np.arange(6)[::-1]
    rep = aaa.audit(imp, imp.copy())
    assert rep["cross"]["spearman"] == 1.0 and rep["verdict"] == "consistent"


def _raises(fn, *a, **k):
    try:
        fn(*a, **k)
    except ValueError:
        return True
    return False


def test_bad_input():
    good = np.abs(np.random.default_rng(0).normal(size=(30, 5)))
    assert _raises(aaa.audit, good, good[:, :4])                      # shape mismatch
    assert _raises(aaa.audit, good[:8], good[:8])                      # too few refits
    assert _raises(aaa.audit, -good, good)                             # signed values
    bad = good.copy(); bad[0, 0] = np.nan
    assert _raises(aaa.audit, bad, good)                               # NaN
    assert _raises(aaa.audit, good[0], good[0])                        # 1-D
    assert _raises(aaa.audit, good, good, k=5)                         # k too large
    assert _raises(aaa.audit, good, good, names=["a", "b"])            # wrong names
    assert _raises(aaa.audit, good, good, phi_a=np.zeros((30, 4, 5)))  # phi without X and phi_b
    assert _raises(aaa.audit, good, good, X=np.zeros((4, 5)), phi_a=np.zeros((30, 4, 5)),
                   phi_b=np.zeros((30, 4, 4)))                         # phi shapes differ
    assert _raises(aaa.audit, [["a"] * 5] * 30, good)                  # not numeric
    assert _raises(aaa.audit, good, good, scores={"A": 1.0})           # incomplete scores
    assert _raises(aaa.paired_refits, np.zeros((10, 3)), np.zeros(10), _ridge_families())


def test_tied_refit_rejected():
    """A refit whose importances are all equal makes Spearman NaN; it must be refused, not read as a gap."""
    rng = np.random.default_rng(2)
    imp = np.abs(rng.normal(size=(30, 6))) + np.arange(6)[::-1]
    tied = imp.copy()
    tied[4] = 1.0
    assert _raises(aaa.audit, tied, imp.copy())
    assert _raises(aaa.audit, imp, tied)
    for mod in (aaa, inv):
        assert _raises(mod.signflip_pvalue, np.array([0.1, np.nan, -0.2, 0.0, 0.3]))
        assert _raises(mod.signflip_pvalue, np.array([]))
    # group level: one refit whose attributions are all zero gives all-equal group importances
    X = rng.normal(size=(200, 6))
    X[:, 5] = X[:, 0] + 0.01 * rng.normal(size=200)
    phi = rng.normal(size=(30, 200, 6)) * np.arange(1, 7)
    phi_b = phi.copy()
    phi_b[3] = 0.0
    ia, ib = np.abs(phi).mean(1), np.abs(phi_b).mean(1)
    ib[3] = np.arange(6, dtype=float)                                   # feature level stays valid
    assert _raises(aaa.audit, ia, ib, X=X, phi_a=phi, phi_b=phi_b)


def test_topk_jaccard_all_tied():
    """All features tied: the top-k sets are empty; this must not divide by zero."""
    for mod in (aaa, inv):
        assert np.isnan(mod.topk_jaccard(np.ones(6), np.ones(6), k=2))
        assert 0.0 <= mod.topk_jaccard(np.ones(6), np.arange(6.0), k=2) <= 1.0


def _brute_shap(m, x, Z):
    """Interventional Shapley values of model m at row x against background Z, over all 2^d coalitions."""
    from math import factorial
    d = len(x)
    masks = ((np.arange(2 ** d)[:, None] >> np.arange(d)[None, :]) & 1).astype(bool)
    v = np.array([m.predict(np.where(S[None, :], x[None, :], Z)).mean() for S in masks])
    size = masks.sum(1)
    w = np.array([factorial(k) * factorial(d - k - 1) / factorial(d) for k in range(d)])
    phi = np.zeros(d)
    for j in range(d):
        without = ~masks[:, j]
        with_j = np.flatnonzero(without) + (1 << j)
        phi[j] = (w[size[without]] * (v[with_j] - v[without])).sum()
    return phi


def test_closed_form_shap_matches_brute_force():
    """The closed-form interventional SHAP of investigate.py equals brute-force Shapley values (1,024 coalitions)."""
    rng = np.random.default_rng(11)
    S, f = inv.scenario("correlated_nonlinear", 1.0)
    X, y = inv.draw(rng, S, f, 400)
    T = np.quantile(X, inv.KNOTS, axis=0).T
    Z = X[:50]
    for m in [inv.fit(X, y, fam, T) for fam in inv.FAMILIES] + [f]:
        exact = m.shap(X[50:53], Z)
        brute = np.array([_brute_shap(m, x, Z) for x in X[50:53]])
        assert np.max(np.abs(exact - brute)) < 1e-9


def _ols_family(drop=None):
    """OLS (optionally without one feature) with exact interventional SHAP for a linear model."""
    def fit(X, y):
        keep = [j for j in range(X.shape[1]) if j != drop]
        A = np.column_stack([np.ones(len(X)), X[:, keep]])
        coef = np.linalg.lstsq(A, y, rcond=None)[0]
        beta = np.zeros(X.shape[1])
        beta[keep] = coef[1:]
        return beta
    return fit, (lambda beta, Xe, Zb: beta * (Xe - Zb.mean(0)))


def test_no_displaced_list_under_proxy_substitution():
    """Review 2 example: x5 is a 0.95 proxy of x0; a model without x0 shifts importance to x5. The verdict is
    proxy substitution, and the tool must not list displaced features under it (only after families disagree)."""
    rng = np.random.default_rng(7)
    n = 1000
    X = rng.normal(size=(n, 6))
    X[:, 5] = 0.95 * X[:, 0] + np.sqrt(1 - 0.95 ** 2) * rng.normal(size=n)
    y = X[:, :5] @ np.array([1.0, 0.8, 0.6, 0.4, 0.2]) + rng.normal(size=n)
    imps, phis = aaa.paired_refits(X, y, {"full": _ols_family(), "no_x0": _ols_family(drop=0)}, B=30, seed=1)
    rep = aaa.audit(imps["full"], imps["no_x0"], X=X, phi_a=phis["full"], phi_b=phis["no_x0"],
                    family_a="full", family_b="no_x0")
    assert rep["verdict"] == "proxy substitution"
    assert rep["displaced"] == []
    # the raw displacement table is still returned: x0 and x5 move by more than two ranks
    assert abs(rep["displacement"]["mean"][0]) >= 2 and abs(rep["displacement"]["mean"][5]) >= 2
    # dropping a feature with no proxy is a real disagreement, and then the list is given
    imps, phis = aaa.paired_refits(X, y, {"full": _ols_family(), "no_x1": _ols_family(drop=1)}, B=30, seed=1)
    rep = aaa.audit(imps["full"], imps["no_x1"], X=X, phi_a=phis["full"], phi_b=phis["no_x1"])
    assert rep["verdict"] == "families disagree"
    assert 1 in rep["displaced"]


def test_too_few_rows_in_X_rejected():
    """The correlation grouping needs a real feature matrix; 10 rows beside 300-row attributions is refused."""
    rng = np.random.default_rng(8)
    phi = rng.normal(size=(30, 300, 6)) * np.arange(1, 7)
    imp = np.abs(phi).mean(1)
    assert _raises(aaa.audit, imp, imp.copy(), X=rng.normal(size=(10, 6)), phi_a=phi, phi_b=phi.copy())
    rep = aaa.audit(imp, imp.copy(), X=rng.normal(size=(300, 6)), phi_a=phi, phi_b=phi.copy())
    assert rep["verdict"] == "consistent"


def test_cli():
    rng = np.random.default_rng(3)
    a = np.abs(rng.normal(size=(30, 4))) + np.array([3, 2, 1, 0])
    b = np.abs(rng.normal(size=(30, 4))) + np.array([0, 1, 2, 3])
    with tempfile.TemporaryDirectory() as d:
        for nm, m in (("a.csv", a), ("b.csv", b)):
            np.savetxt(os.path.join(d, nm), m, delimiter=",", header="w,x,y,z", comments="")
        out = subprocess.run([sys.executable, "-B", aaa.__file__,
                              os.path.join(d, "a.csv"), os.path.join(d, "b.csv"), "--json"],
                             capture_output=True, text=True, check=True).stdout
    rep = json.loads(out)
    assert rep["verdict"] == "families disagree (grouping not checked)"
    assert rep["p_feature"] < 0.05


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    passed = failed = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
            print("PASS", name)
        except Exception as e:  # noqa: BLE001
            failed += 1
            print("FAIL", name, repr(e))
    print(f"{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
