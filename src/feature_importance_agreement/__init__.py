"""attribution_agreement_audit 0.1.0: do two model families tell the same feature-importance story?

A prototype from The Science of Insight case study "attribution-stability" (Data Science Methods,
2026-12-17). Tested only in that study's simulations. Not peer reviewed.

What it does
    Takes global feature importances (for example mean |SHAP| per feature) from two model families, each
    refitted on the same B bootstrap resamples of a team's training data (replicate b of family A and of
    family B must come from the same resample). Following Hidayat and colleagues, it pairs replicates
    into B/2 disjoint units and compares within-family agreement (two resamples, one family) with
    cross-family agreement (one resample, two families), using Spearman rank correlation, Kendall tau-b and
    top-k Jaccard. A one-sided exact sign-flip test asks whether cross-family agreement is lower than
    within-family agreement. If per-row attributions and the feature matrix are given, it repeats the test on
    groups of features correlated at |r| >= 0.9 (attributions summed within group, which SHAP additivity
    allows), and returns a verdict:
        consistent            the feature-level test does not reject
        proxy substitution    the feature-level test rejects, the group-level test does not
        families disagree     the group-level test rejects too
    After a "families disagree" verdict only, it lists the features displaced by at least two ranks with a 95%
    bootstrap interval that excludes zero (the full displacement table is always returned), and, if held-out
    scores are given, warns when they are too close to say which family to trust.

When to trust it (in our simulations: 10 Gaussian features, ridge families with exact SHAP, 30 refits)
    * With 1,000 rows and no family missing signal, the "families disagree" verdict never appeared in the
      study's datasets, with or without correlated proxies; the test was conservative, perhaps because the
      cross-family pairs share a resample (this explanation was not tested).
    * When one family missed a squared effect and an interaction, it said "families disagree" in most datasets
      even when the two families' held-out R2 were about equal on average, and the displaced features named
      the missed ones in almost every such case.
    * When correlated zero-effect proxies triggered the feature-level test, the verdict was "proxy
      substitution", not "families disagree".
    (The study's log gives the exact numbers; they are not repeated here so that they cannot drift.)

When not to trust it
    * A "consistent" verdict is weak evidence: with 300 rows the test missed most real disagreements.
    * The displacement rule is noisy with correlated features and small samples: applied to every dataset,
      before any verdict, it flagged a feature in most 300-row datasets with proxies and no missed signal.
      That is why the tool lists displaced features only after a "families disagree" verdict; the raw
      displacement table it always returns should be read with that in mind, and the group-level view preferred.
    * Agreement is not correctness. Two families can agree and both be wrong; the tool never says which
      ranking is true. Higher held-out accuracy picked the family closer to the truth only when the
      accuracy gap was clear; at parity it was no better than a coin.
    * Within-family agreement here is conditional on one dataset (bootstrap), not on new populations.
    * Not tested on trees, neural networks, sampling explainers (KernelSHAP, LIME), classification, local
      (per-row) explanations or real data.

Python
    from attribution_agreement_audit import audit, paired_refits
    imps, phis = paired_refits(X, y, {"linear": (fit_lin, shap_lin), "boosted": (fit_gb, shap_gb)}, B=30, seed=1)
    rep = audit(imps["linear"], imps["boosted"], names=cols, X=X, phi_a=phis["linear"], phi_b=phis["boosted"],
                scores={"linear": 0.71, "boosted": 0.72})
    print(rep.summary())

Command line (importance CSVs: header of feature names, one row per refit, same resample order)
    python attribution_agreement_audit.py imp_a.csv imp_b.csv [--X X.csv --phi-a phi_a.npy --phi-b phi_b.npy]
                                          [--score-a 0.71 --score-b 0.72] [--k 3] [--json]
"""
import json
import sys

import numpy as np

__version__ = "0.1.0"
TOPK = 3
MIN_X_ROWS = 50   # fewest rows of X for the correlation grouping (the study used 300 or 1,000)


# ---------------- agreement measures ----------------
def rankdata(v):
    """Ranks of v in descending order of importance (1 = most important), ties get their average rank."""
    v = np.asarray(v, float)
    order = np.argsort(-v, kind="mergesort")
    r = np.empty(len(v))
    sv = v[order]
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and sv[j + 1] == sv[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r


def spearman(a, b):
    """Spearman rank correlation with average ranks (Pearson correlation of the ranks)."""
    ra, rb = rankdata(a), rankdata(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def kendall_tau_b(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    da = np.sign(a[:, None] - a[None, :])
    db = np.sign(b[:, None] - b[None, :])
    iu = np.triu_indices(len(a), 1)
    sa, sb = da[iu], db[iu]
    num = (sa * sb).sum()
    den = np.sqrt((sa != 0).sum() * (sb != 0).sum())
    return float(num / den) if den > 0 else float("nan")


def topk_jaccard(a, b, k=TOPK):
    """Jaccard similarity of the sets of features whose average rank is at most k (ties at the edge included).
    NaN when both sets are empty (both vectors tied so widely that no feature has average rank k or better)."""
    ta, tb = set(np.flatnonzero(rankdata(a) <= k)), set(np.flatnonzero(rankdata(b) <= k))
    un = ta | tb
    return len(ta & tb) / len(un) if un else float("nan")


def chance_topk_jaccard(d, k=TOPK):
    """Expected Jaccard similarity of two independent uniformly random k-subsets of d features."""
    from math import comb
    tot = 0.0
    for m in range(0, k + 1):
        if k - m > d - k:
            continue
        p = comb(k, m) * comb(d - k, k - m) / comb(d, k)
        tot += p * m / (2 * k - m)
    return tot


def within_cross_units(imp_a, imp_b, metric=spearman):
    """Disjoint-pair units as in Hidayat and colleagues: replicates 2u and 2u+1 form unit u.
    Returns within_a, within_b, cross and D = cross - (within_a + within_b)/2 per unit."""
    imp_a, imp_b = np.asarray(imp_a, float), np.asarray(imp_b, float)
    U = min(len(imp_a), len(imp_b)) // 2
    wa = np.array([metric(imp_a[2 * u], imp_a[2 * u + 1]) for u in range(U)])
    wb = np.array([metric(imp_b[2 * u], imp_b[2 * u + 1]) for u in range(U)])
    cr = np.array([(metric(imp_a[2 * u], imp_b[2 * u]) + metric(imp_a[2 * u + 1], imp_b[2 * u + 1])) / 2
                   for u in range(U)])
    return {"within_a": wa, "within_b": wb, "cross": cr, "D": cr - (wa + wb) / 2}


def signflip_pvalue(D):
    """One-sided exact sign-flip p-value for mean(D) < 0 (cross-family agreement lower than within-family).
    Exact over all 2^U sign patterns for U <= 16, otherwise 20,000 seeded random flips."""
    D = np.asarray(D, float)
    if D.ndim != 1 or len(D) == 0:
        raise ValueError("D must be a non-empty 1-D array of per-unit gaps")
    bad = np.flatnonzero(~np.isfinite(D))
    if len(bad):
        raise ValueError(f"D is not finite in units {bad.tolist()} (usually a refit whose importances are all "
                         "equal, which makes rank agreement undefined); the paired test cannot be run")
    U = len(D)
    obs = D.mean()
    if U <= 16:
        signs = ((np.arange(2 ** U)[:, None] >> np.arange(U)[None, :]) & 1) * 2 - 1
    else:
        signs = np.random.default_rng(0).choice([-1, 1], size=(20000, U))
    null = (signs * np.abs(D)[None, :]).mean(1)
    return float((null <= obs + 1e-12).mean())


def correlation_groups(X, threshold=0.9):
    """Single-linkage groups of features whose absolute Pearson correlation is at least threshold."""
    C = np.abs(np.corrcoef(np.asarray(X, float), rowvar=False))
    d = C.shape[0]
    lab = np.arange(d)
    for i in range(d):
        for j in range(i + 1, d):
            if C[i, j] >= threshold:
                a, b = lab[i], lab[j]
                lab[lab == max(a, b)] = min(a, b)
    _, lab = np.unique(lab, return_inverse=True)
    return lab


def group_importance(phi, groups):
    """Group-level global importance: mean over rows of |sum of the group's SHAP values| (additivity)."""
    phi = np.asarray(phi, float)
    G = groups.max() + 1
    S = np.zeros((phi.shape[0], G))
    for g in range(G):
        S[:, g] = phi[:, groups == g].sum(1)
    return np.abs(S).mean(0)


def rank_displacement(imp_a, imp_b, rng=None, n_boot=2000):
    """Per-feature rank difference (rank under A minus rank under B, rank 1 = most important) over paired
    replicates, with a 95% percentile bootstrap interval over replicates. Negative: A ranks it higher."""
    imp_a, imp_b = np.asarray(imp_a, float), np.asarray(imp_b, float)
    R = np.array([rankdata(a) - rankdata(b) for a, b in zip(imp_a, imp_b)])
    rng = np.random.default_rng(0) if rng is None else rng
    idx = rng.integers(0, len(R), (n_boot, len(R)))
    bm = R[idx].mean(1)
    return {"mean": R.mean(0), "lo": np.quantile(bm, 0.025, axis=0), "hi": np.quantile(bm, 0.975, axis=0)}


def verdict(p_feature, p_group, alpha=0.05):
    """The tool's verdict from the feature-level and group-level one-sided paired tests."""
    if p_feature >= alpha:
        return "consistent"
    if p_group >= alpha:
        return "proxy substitution"
    return "families disagree"


def displaced(disp, min_ranks=2.0):
    """Indices of features whose mean rank displacement is at least min_ranks and whose interval excludes 0."""
    m = np.asarray(disp["mean"])
    ok = ((np.asarray(disp["lo"]) > 0) | (np.asarray(disp["hi"]) < 0)) & (np.abs(m) >= min_ranks)
    return np.flatnonzero(ok)


def wilson(k, n, z=1.96):
    """Wilson score 95% interval for k successes in n trials, as {"lo", "hi"}."""
    if n == 0:
        return {"lo": 0.0, "hi": 1.0}
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {"lo": float(max(0.0, c - h)), "hi": float(min(1.0, c + h))}


# ---------------- input checks ----------------
def _imp(name, a):
    try:
        a = np.asarray(a, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a numeric array of shape (refits, features)")
    if a.ndim != 2:
        raise ValueError(f"{name} must have shape (refits, features); got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN or infinite values")
    if np.any(a < 0):
        raise ValueError(f"{name} has negative values; pass importances such as mean |SHAP|, not signed SHAP")
    return a


def _check(imp_a, imp_b, k):
    imp_a, imp_b = _imp("imp_a", imp_a), _imp("imp_b", imp_b)
    if imp_a.shape != imp_b.shape:
        raise ValueError(f"imp_a and imp_b must have the same shape (same refits, same features); got "
                         f"{imp_a.shape} and {imp_b.shape}")
    Bn, d = imp_a.shape
    if Bn < 10:
        raise ValueError(f"need at least 10 refits per family (5 disjoint pairs) for the paired test; got {Bn}")
    if d < 3:
        raise ValueError(f"need at least 3 features; got {d}")
    if not (isinstance(k, (int, np.integer)) and 1 <= k < d):
        raise ValueError(f"k must be a whole number from 1 to {d - 1}; got {k}")
    if Bn % 2:
        imp_a, imp_b = imp_a[:-1], imp_b[:-1]
    _no_tied_refits(("imp_a", imp_a), ("imp_b", imp_b))
    return imp_a, imp_b


def _no_tied_refits(*named, what="importances"):
    """Refuse refits whose importances are all equal: rank agreement with them is undefined (NaN), and a NaN gap
    must not reach the paired test."""
    for name, a in named:
        tied = np.flatnonzero(np.all(a == a[:, :1], axis=1))
        if len(tied):
            raise ValueError(f"{name} has refits whose {what} are all equal (rows {tied.tolist()}); rank agreement "
                             "is undefined for them. Check those refits, or drop them from both families")


# ---------------- the audit ----------------
class Report(dict):
    """The audit result (a dict) with a readable summary()."""

    def summary(self):
        n = self["names"]
        L = [f"attribution_agreement_audit {__version__}: {self['family_a']} vs {self['family_b']}, "
             f"{self['refits']} paired refits, {len(n)} features",
             f"  within-family Spearman: {self['within_a']['spearman']:.3f} ({self['family_a']}), "
             f"{self['within_b']['spearman']:.3f} ({self['family_b']}); cross-family: {self['cross']['spearman']:.3f}",
             f"  top-{self['k']} Jaccard within {self['within_a']['jaccard']:.2f} / {self['within_b']['jaccard']:.2f}, "
             f"cross {self['cross']['jaccard']:.2f}, two random top-{self['k']} sets {self['chance_jaccard']:.2f}",
             f"  one-sided paired test (cross lower than within): p = {self['p_feature']:.4f}"]
        if self.get("p_group") is not None:
            L.append(f"  same test on {self['n_groups']} groups correlated at |r| >= {self['group_threshold']}: "
                     f"p = {self['p_group']:.4f}")
        L.append(f"  VERDICT: {self['verdict']}")
        for j in self["displaced"]:
            m = self["displacement"]["mean"][j]
            who = self["family_a"] if m < 0 else self["family_b"]
            L.append(f"    {n[j]}: ranked {abs(m):.1f} places higher by {who} "
                     f"(95% interval {self['displacement']['lo'][j]:.1f} to {self['displacement']['hi'][j]:.1f})")
        for w in self["warnings"]:
            L.append("  WARNING: " + w)
        return "\n".join(L)


def audit(imp_a, imp_b, names=None, X=None, phi_a=None, phi_b=None, family_a="A", family_b="B",
          scores=None, k=TOPK, group_threshold=0.9, alpha=0.05, min_ranks=2.0, score_tol=0.01, seed=0):
    """Compare two model families' feature importances over paired bootstrap refits.

    imp_a, imp_b: arrays (refits, features) of non-negative global importances; row b of each from the same
        bootstrap resample. phi_a, phi_b: optional per-refit attribution arrays (refits, rows, features) on the
        same explained rows, with X (rows, features) for the correlation groups. scores: optional
        {family_a: held-out score, family_b: held-out score}, higher is better."""
    imp_a, imp_b = _check(imp_a, imp_b, k)
    Bn, d = imp_a.shape
    names = [f"x{j}" for j in range(d)] if names is None else [str(x) for x in names]
    if len(names) != d:
        raise ValueError(f"names has {len(names)} entries for {d} features")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    out = {"family_a": family_a, "family_b": family_b, "refits": Bn, "names": names, "k": k,
           "chance_jaccard": chance_topk_jaccard(d, k), "warnings": []}
    mets = {"spearman": spearman, "kendall": kendall_tau_b,
            "jaccard": lambda a, b: topk_jaccard(a, b, k)}
    units = {m: within_cross_units(imp_a, imp_b, f) for m, f in mets.items()}
    out["within_a"] = {m: float(u["within_a"].mean()) for m, u in units.items()}
    out["within_b"] = {m: float(u["within_b"].mean()) for m, u in units.items()}
    out["cross"] = {m: float(u["cross"].mean()) for m, u in units.items()}
    out["gap_D"] = float(units["spearman"]["D"].mean())
    out["p_feature"] = signflip_pvalue(units["spearman"]["D"])
    out["p_group"], out["n_groups"], out["group_threshold"] = None, None, group_threshold
    have_phi = phi_a is not None and phi_b is not None and X is not None
    if have_phi:
        X = np.asarray(X, float)
        pa = np.asarray(phi_a, float)[:Bn]
        pb = np.asarray(phi_b, float)[:Bn]
        if X.ndim != 2 or X.shape[1] != d:
            raise ValueError(f"X must have shape (rows, {d})")
        if pa.ndim != 3 or pa.shape != pb.shape or pa.shape[0] != Bn or pa.shape[2] != d:
            raise ValueError(f"phi_a and phi_b must both have shape ({Bn}, rows, {d})")
        if not (np.all(np.isfinite(pa)) and np.all(np.isfinite(pb)) and np.all(np.isfinite(X))):
            raise ValueError("X, phi_a and phi_b must be finite")
        if X.shape[0] < MIN_X_ROWS:
            raise ValueError(f"X has {X.shape[0]} rows; the correlation grouping needs at least {MIN_X_ROWS} "
                             "(pass the training feature matrix, not a few rows)")
        g = correlation_groups(X, group_threshold)
        out["groups"] = g.tolist()
        out["n_groups"] = int(g.max() + 1)
        if out["n_groups"] < d:
            ga = np.array([group_importance(p, g) for p in pa])
            gb = np.array([group_importance(p, g) for p in pb])
            _no_tied_refits(("phi_a", ga), ("phi_b", gb), what="group importances")
            out["p_group"] = signflip_pvalue(within_cross_units(ga, gb)["D"])
        else:
            out["p_group"] = out["p_feature"]
    elif phi_a is not None or phi_b is not None:
        raise ValueError("the group check needs X, phi_a and phi_b together")
    pg = out["p_group"] if out["p_group"] is not None else out["p_feature"]
    out["verdict"] = verdict(out["p_feature"], pg, alpha)
    if not have_phi and out["verdict"] != "consistent":
        out["verdict"] = "families disagree (grouping not checked)"
        out["warnings"].append("correlated features were not grouped (pass X, phi_a and phi_b); in our "
                               "simulation zero-effect proxies alone produced a feature-level gap")
    disp = rank_displacement(imp_a, imp_b, rng=np.random.default_rng(seed))
    out["displacement"] = {k2: v.tolist() for k2, v in disp.items()}
    # Listed only after a families disagree verdict: applied to every dataset, the displacement rule was noisy
    # with correlated proxies in the study, which is exactly the proxy substitution case.
    out["displaced"] = displaced(disp, min_ranks).tolist() if out["verdict"].startswith("families disagree") else []
    if out["verdict"] == "consistent":
        out["warnings"].append("consistent is weak evidence: the test misses many real disagreements, "
                               "especially with few rows; agreement does not mean either ranking is right")
    if scores is not None:
        try:
            sa, sb = float(scores[family_a]), float(scores[family_b])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"scores must map {family_a!r} and {family_b!r} to numbers")
        out["score_gap"] = sb - sa
        if abs(sb - sa) < score_tol and out["verdict"] != "consistent":
            out["warnings"].append(f"held-out scores differ by less than {score_tol}; in our simulation "
                                   "accuracy at parity did not tell which family's ranking was closer to the truth")
    if Bn < 30:
        out["warnings"].append(f"only {Bn} refits; the study used 30")
    return Report(out)


def paired_refits(X, y, families, B=30, n_eval=300, n_bg=200, seed=0):
    """Refit every family on the same B bootstrap resamples and explain the same rows.

    families: {name: (fit, explain)} with fit(X, y) -> model and explain(model, X_eval, X_background) ->
    attributions (rows, features). Returns ({name: importances (B, features)}, {name: attributions (B, rows, features)})."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    if X.ndim != 2 or len(X) != len(y) or len(X) < 20:
        raise ValueError("X must be (rows, features) with at least 20 rows and y one value per row")
    if not families or len(families) < 2:
        raise ValueError("give at least two families")
    rng = np.random.default_rng(seed)
    n = len(X)
    ev = rng.choice(n, min(n_eval, n), replace=False)
    bg = rng.choice(n, min(n_bg, n), replace=False)
    boots = [rng.integers(0, n, n) for _ in range(B)]
    imps, phis = {}, {}
    for name, (fit_fn, explain_fn) in families.items():
        ph = [np.asarray(explain_fn(fit_fn(X[i], y[i]), X[ev], X[bg]), float) for i in boots]
        phis[name] = np.array(ph)
        imps[name] = np.abs(phis[name]).mean(1)
    return imps, phis


def _read_csv(path):
    with open(path) as fh:
        header = fh.readline().strip().split(",")
    return header, np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Do two model families tell the same feature-importance story?")
    ap.add_argument("imp_a"), ap.add_argument("imp_b")
    ap.add_argument("--name-a", default="A"), ap.add_argument("--name-b", default="B")
    ap.add_argument("--X"), ap.add_argument("--phi-a"), ap.add_argument("--phi-b")
    ap.add_argument("--score-a", type=float), ap.add_argument("--score-b", type=float)
    ap.add_argument("--k", type=int, default=TOPK), ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    na, ia = _read_csv(a.imp_a)
    nb, ib = _read_csv(a.imp_b)
    if na != nb:
        raise SystemExit("the two importance files must have the same header")
    X = np.loadtxt(a.X, delimiter=",", skiprows=1, ndmin=2) if a.X else None
    pa = np.load(a.phi_a) if a.phi_a else None
    pb = np.load(a.phi_b) if a.phi_b else None
    sc = {a.name_a: a.score_a, a.name_b: a.score_b} if a.score_a is not None and a.score_b is not None else None
    rep = audit(ia, ib, names=na, X=X, phi_a=pa, phi_b=pb, family_a=a.name_a, family_b=a.name_b, scores=sc, k=a.k)
    print(json.dumps(rep, indent=1) if a.json else rep.summary())


if __name__ == "__main__":
    main(sys.argv[1:])
