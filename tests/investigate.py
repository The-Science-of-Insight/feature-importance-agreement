"""Active synthesis: our own investigation of one candidate, bounded at four rounds.

Data Science Methods, issue 19 (2026-12-17), theme "attribution-stability" (SHAP rankings that repeat on one
model change when the model family changes). Our own simulations, not peer reviewed, not evidence for the
theme's grade.

Opening question: when two model families trained on the same data give different SHAP feature rankings, can
a team tell from the rankings and the data alone whether the disagreement comes from correlated
(substitutable) features, from one family missing part of the signal, or from resampling noise; and do the
checks the papers use (within-model versus cross-model agreement on bootstrap refits with a paired test,
grouping correlated features, chance baselines) separate these cases in a simulation where the true
attributions are known? We set no expected answer. Each round's question was chosen after reading the
previous round's result, and every round is reported.

Run everything:   python investigate.py
Run one round:    python investigate.py R2
Faster, rougher:  python investigate.py --scale 0.25      (numpy only; also runs in the browser)

Setting: 10 Gaussian features, a known regression function made of terms in one or two features, and three
ridge regression families (linear; additive hinge splines; linear plus squares and pairwise products). Every
fitted model and the true function have the same form, so interventional SHAP values are computed exactly in
closed form against a background sample (no sampling explainer). Global importance is mean |SHAP|.

The functions rankdata(), spearman(), kendall_tau_b(), topk_jaccard(), within_cross_units(),
signflip_pvalue(), correlation_groups(), group_importance() and chance_topk_jaccard() are the ones the tool
attribution_agreement_audit.py packages; the tests check that the tool reproduces them exactly.
"""
import json, os, sys, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

SEED, SCALE = 20261217, 1.0
D = 10                 # features
N_TRAIN = 1000         # rows per dataset
N_TEST = 2000          # held-out rows for R2
N_EVAL = 300           # rows explained
N_BG = 200             # background rows (from the training data)
B = 30                 # bootstrap refits per family (15 disjoint pairs)
TOPK = 3
N_TRUTH = 20000        # rows for the true importance (explained and background)
KNOTS = (0.1, 0.3, 0.5, 0.7, 0.9)
FAMILIES = ("linear", "additive", "pairwise")


def n_scaled(n, lo=4):
    return max(lo, int(round(n * SCALE)))


# ---------------- agreement measures (shared with the tool) ----------------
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


METRICS = {"spearman": spearman, "kendall": kendall_tau_b, "jaccard": topk_jaccard}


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


# ---------------- models of the form: sum of one-feature terms + pairwise products ----------------
class PairModel:
    """f(x) = c0 + sum_j g_j(x_j) + sum_{j<k} C_jk x_j x_k, g_j(x) = b_j x + q_j x^2 + sum_t H_jt max(0, x - T_jt)."""

    def __init__(self, c0, b, q, H, T, C):
        self.c0, self.b, self.q, self.H, self.T, self.C = c0, b, q, H, T, C   # C symmetric, zero diagonal

    def single(self, X):
        G = self.b * X + self.q * X ** 2
        if self.H is not None:
            G = G + (self.H[None, :, :] * np.maximum(0.0, X[:, :, None] - self.T[None, :, :])).sum(2)
        return G

    def predict(self, X):
        return self.c0 + self.single(X).sum(1) + 0.5 * ((X @ self.C) * X).sum(1)

    def shap(self, X, Z):
        """Exact interventional SHAP values of every row of X against background Z."""
        phi = self.single(X) - self.single(Z).mean(0)
        if np.any(self.C):
            mz = Z.mean(0)
            M2 = Z.T @ Z / len(Z)
            XC = X @ self.C
            phi = phi + 0.5 * (X * (self.C @ mz)[None, :] - (self.C * M2).sum(1)[None, :] + X * XC - mz[None, :] * XC)
        return phi


def design(X, family, T):
    d = X.shape[1]
    cols = [X]
    if family == "additive":
        cols.append(np.maximum(0.0, X[:, :, None] - T[None, :, :]).reshape(len(X), -1))
    if family == "pairwise":
        cols.append(X ** 2)
        iu = np.triu_indices(d, 1)
        cols.append(X[:, iu[0]] * X[:, iu[1]])
    return np.hstack(cols)


def fit(X, y, family, T, lam=1.0):
    """Ridge on standardized basis columns (penalty lam), mapped back to a PairModel."""
    d = X.shape[1]
    A = design(X, family, T)
    mu, sd = A.mean(0), A.std(0)
    sd[sd == 0] = 1.0
    As = (A - mu) / sd
    coef = np.linalg.solve(As.T @ As + lam * np.eye(As.shape[1]), As.T @ (y - y.mean())) / sd
    c0 = y.mean() - mu @ coef
    b = coef[:d].copy()
    q = np.zeros(d)
    H = None
    C = np.zeros((d, d))
    if family == "additive":
        H = coef[d:].reshape(d, -1)
    if family == "pairwise":
        q = coef[d:2 * d].copy()
        iu = np.triu_indices(d, 1)
        C[iu] = coef[2 * d:]
        C = C + C.T
    return PairModel(c0, b, q, H, T if H is not None else None, C)


# ---------------- scenarios ----------------
def scenario(name, strength=1.0):
    """Covariance and true function for a named scenario; strength scales the squared and interaction terms."""
    S = np.eye(D)
    b = np.array([1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0, 0.0])
    q = np.zeros(D)
    C = np.zeros((D, D))
    if name in ("correlated", "correlated_nonlinear"):
        for j, k in ((0, 8), (2, 9)):         # zero-effect proxies of two real features
            S[j, k] = S[k, j] = 0.95
    if name in ("nonlinear", "correlated_nonlinear"):
        b = np.array([1.0, 0.8, 0.0, 0.0, 0.0, 0.3, 0.2, 0.1, 0.0, 0.0])
        q[2] = 0.6 * strength                  # symmetric effect: invisible to a linear fit
        C[3, 4] = C[4, 3] = 0.8 * strength     # interaction: invisible to linear and additive fits
    return S, PairModel(0.0, b, q, None, None, C)


NOISE = 1.0


def draw(rng, S, f, n):
    X = rng.multivariate_normal(np.zeros(D), S, size=n)
    return X, f.predict(X) + NOISE * rng.standard_normal(n)


def true_importance(rng, S, f):
    Xe = rng.multivariate_normal(np.zeros(D), S, size=N_TRUTH)
    Zb = rng.multivariate_normal(np.zeros(D), S, size=N_TRUTH)
    return np.abs(f.shap(Xe, Zb)).mean(0)


def r2(y, p):
    return float(1 - ((y - p) ** 2).mean() / y.var())


def one_dataset(rng, S, f, n=None, families=FAMILIES):
    """One dataset: bootstrap refits of every family; global importance per refit; full-data fit."""
    N_TRAIN = n or globals()["N_TRAIN"]
    X, y = draw(rng, S, f, N_TRAIN)
    Xt, yt = draw(rng, S, f, N_TEST)
    T = np.quantile(X, KNOTS, axis=0).T
    ev = rng.choice(N_TRAIN, N_EVAL, replace=False)
    bg = rng.choice(N_TRAIN, N_BG, replace=False)
    Xe, Zb = X[ev], X[bg]
    boots = [rng.integers(0, N_TRAIN, N_TRAIN) for _ in range(B)]
    out = {}
    for fam in families:
        imps, phis = [], []
        for idx in boots:
            m = fit(X[idx], y[idx], fam, T)
            ph = m.shap(Xe, Zb)
            phis.append(ph)
            imps.append(np.abs(ph).mean(0))
        full = fit(X, y, fam, T)
        out[fam] = {"imp": np.array(imps), "phi": phis, "r2": r2(yt, full.predict(Xt)),
                    "full_imp": np.abs(full.shap(Xe, Zb)).mean(0)}
    return X, out


def mean_ci(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0}


# ---------------- rounds ----------------
PAIRS = (("linear", "additive"), ("linear", "pairwise"), ("additive", "pairwise"))


def round1(rng):
    """Within- versus cross-family agreement in three known-truth scenarios."""
    M = n_scaled(20)
    res = {"datasets": M, "refits": B, "n": N_TRAIN, "d": D, "k": TOPK,
           "chance_jaccard": chance_topk_jaccard(D, TOPK)}
    for name in ("linear", "correlated", "nonlinear"):
        S, f = scenario(name)
        tru = true_importance(rng, S, f)
        acc = {fam: {"within": [], "truth": [], "truth_jacc": [], "r2": []} for fam in FAMILIES}
        cross = {f"{a}_vs_{b}": {"cross": [], "D": [], "reject": []} for a, b in PAIRS}
        for _ in range(M):
            X, out = one_dataset(rng, S, f)
            for fam in FAMILIES:
                u = within_cross_units(out[fam]["imp"], out[fam]["imp"])
                acc[fam]["within"].append(u["within_a"].mean())
                mimp = out[fam]["imp"].mean(0)
                acc[fam]["truth"].append(spearman(mimp, tru))
                acc[fam]["truth_jacc"].append(topk_jaccard(mimp, tru))
                acc[fam]["r2"].append(out[fam]["r2"])
            for a, b in PAIRS:
                u = within_cross_units(out[a]["imp"], out[b]["imp"])
                c = cross[f"{a}_vs_{b}"]
                c["cross"].append(u["cross"].mean())
                c["D"].append(u["D"].mean())
                c["reject"].append(signflip_pvalue(u["D"]) < 0.05)
        res[name] = {"true_importance": tru.tolist(),
                     "families": {fam: {"within_spearman": mean_ci(v["within"]), "truth_spearman": mean_ci(v["truth"]),
                                        "truth_jaccard": mean_ci(v["truth_jacc"]), "r2": mean_ci(v["r2"])}
                                  for fam, v in acc.items()},
                     "pairs": {p: {"cross_spearman": mean_ci(v["cross"]), "gap_D": mean_ci(v["D"]),
                                   "reject_share": float(np.mean(v["reject"]))} for p, v in cross.items()}}
    return res


def round2(rng):
    """How small an accuracy gap still hides a large ranking gap (linear versus pairwise family)."""
    M = n_scaled(20)
    res = {"datasets": M, "refits": B, "strengths": [], "by_strength": {}}
    for s in (0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0):
        S, f = scenario("nonlinear", s)
        tru = true_importance(rng, S, f)
        rec = {k: [] for k in ("r2_lin", "r2_pair", "r2_gap", "within_lin", "within_pair", "cross", "D", "reject",
                               "truth_lin", "truth_pair", "disp_x2", "disp_x3", "disp_x4", "max_disp")}
        for _ in range(M):
            X, out = one_dataset(rng, S, f)
            u = within_cross_units(out["linear"]["imp"], out["pairwise"]["imp"])
            ml, mp = out["linear"]["imp"].mean(0), out["pairwise"]["imp"].mean(0)
            rl, rp = rankdata(ml), rankdata(mp)
            rec["r2_lin"].append(out["linear"]["r2"]); rec["r2_pair"].append(out["pairwise"]["r2"])
            rec["r2_gap"].append(out["pairwise"]["r2"] - out["linear"]["r2"])
            rec["within_lin"].append(u["within_a"].mean()); rec["within_pair"].append(u["within_b"].mean())
            rec["cross"].append(u["cross"].mean()); rec["D"].append(u["D"].mean())
            rec["reject"].append(signflip_pvalue(u["D"]) < 0.05)
            rec["truth_lin"].append(spearman(ml, tru)); rec["truth_pair"].append(spearman(mp, tru))
            for j in (2, 3, 4):
                rec[f"disp_x{j}"].append(rl[j] - rp[j])
            rec["max_disp"].append(np.abs(rl - rp).max())
        key = f"s{int(round(s * 100)):03d}"
        res["strengths"].append(s)
        res["by_strength"][key] = {"strength": s, "true_rank_x2": float(rankdata(tru)[2]),
                                   "true_rank_x3": float(rankdata(tru)[3]),
                                   "reject_share": float(np.mean(rec.pop("reject"))),
                                   **{k: mean_ci(v) for k, v in rec.items()}}
    return res


def round3(rng):
    """Localising the gap, grouping correlated features, and choosing a family by held-out accuracy."""
    M = n_scaled(40)
    res = {"datasets": M, "refits": B, "group_threshold": 0.9, "settings": {}}
    for key, name, s in (("correlated", "correlated", 1.0), ("nonlin_s020", "nonlinear", 0.2),
                         ("nonlin_s035", "nonlinear", 0.35), ("nonlin_s100", "nonlinear", 1.0)):
        S, f = scenario(name, s)
        tru = true_importance(rng, S, f)
        rec = {k: [] for k in ("reject", "D", "any_flag", "top_is_missed", "n_flagged", "group_D", "group_reject",
                               "n_groups", "higher_r2_closer", "r2_close", "r2_gap")}
        for _ in range(M):
            X, out = one_dataset(rng, S, f)
            A, Bm = out["linear"], out["pairwise"]
            u = within_cross_units(A["imp"], Bm["imp"])
            rej = signflip_pvalue(u["D"]) < 0.05
            rec["reject"].append(rej); rec["D"].append(u["D"].mean())
            disp = rank_displacement(A["imp"], Bm["imp"], rng=np.random.default_rng(int(rng.integers(1 << 30))))
            flag = (disp["lo"] > 0) | (disp["hi"] < 0)
            flag &= np.abs(disp["mean"]) >= 1
            rec["any_flag"].append(bool(flag.any())); rec["n_flagged"].append(int(flag.sum()))
            if rej:
                top = int(np.argmax(np.abs(disp["mean"])))
                rec["top_is_missed"].append(top in (2, 3, 4))
            g = correlation_groups(X, res["group_threshold"])
            ga = np.array([group_importance(ph, g) for ph in A["phi"]])
            gb = np.array([group_importance(ph, g) for ph in Bm["phi"]])
            ug = within_cross_units(ga, gb)
            rec["group_D"].append(ug["D"].mean()); rec["group_reject"].append(signflip_pvalue(ug["D"]) < 0.05)
            rec["n_groups"].append(int(g.max() + 1))
            tl, tp = spearman(A["imp"].mean(0), tru), spearman(Bm["imp"].mean(0), tru)
            gap = Bm["r2"] - A["r2"]
            rec["r2_gap"].append(gap)
            rec["r2_close"].append(abs(gap) < 0.01)
            if tl != tp:
                rec["higher_r2_closer"].append((gap > 0) == (tp > tl))
        out_s = {"reject_share": float(np.mean(rec["reject"])), "gap_D": mean_ci(rec["D"]),
                 "any_flag_share": float(np.mean(rec["any_flag"])), "n_flagged": mean_ci(rec["n_flagged"]),
                 "rejected": int(np.sum(rec["reject"])),
                 "top_is_missed_share": float(np.mean(rec["top_is_missed"])) if rec["top_is_missed"] else None,
                 "group_gap_D": mean_ci(rec["group_D"]), "group_reject_share": float(np.mean(rec["group_reject"])),
                 "n_groups": mean_ci(rec["n_groups"]), "r2_gap": mean_ci(rec["r2_gap"]),
                 "r2_close_share": float(np.mean(rec["r2_close"])),
                 "higher_r2_closer_share": float(np.mean(rec["higher_r2_closer"])),
                 "compared": len(rec["higher_r2_closer"])}
        res["settings"][key] = {k: v for k, v in out_s.items() if v is not None}
    return res


def round4(rng):
    """The tool's combined verdict: false alarms, detection at accuracy parity, and 300 rows."""
    M = n_scaled(80)
    res = {"datasets": M, "refits": B, "settings": {}}
    for key, name, s, n in (("linear_n1000", "linear", 1.0, 1000), ("correlated_n1000", "correlated", 1.0, 1000),
                            ("nonlin_s020_n1000", "nonlinear", 0.2, 1000), ("linear_n300", "linear", 1.0, 300),
                            ("correlated_n300", "correlated", 1.0, 300), ("nonlin_s020_n300", "nonlinear", 0.2, 300)):
        S, f = scenario(name, s)
        counts = {"consistent": 0, "proxy substitution": 0, "families disagree": 0}
        flag1 = flag2 = hit = dis = listed = 0
        r2gap = []
        for _ in range(M):
            X, out = one_dataset(rng, S, f, n=n, families=("linear", "pairwise"))
            A, Bm = out["linear"], out["pairwise"]
            pf = signflip_pvalue(within_cross_units(A["imp"], Bm["imp"])["D"])
            g = correlation_groups(X, 0.9)
            ga = np.array([group_importance(ph, g) for ph in A["phi"]])
            gb = np.array([group_importance(ph, g) for ph in Bm["phi"]])
            pg = signflip_pvalue(within_cross_units(ga, gb)["D"]) if g.max() + 1 < D else pf
            v = verdict(pf, pg)
            counts[v] += 1
            disp = rank_displacement(A["imp"], Bm["imp"], rng=np.random.default_rng(int(rng.integers(1 << 30))))
            flag1 += len(displaced(disp, 1.0)) > 0
            d2 = displaced(disp, 2.0)
            flag2 += len(d2) > 0
            if v == "families disagree":
                dis += 1
                listed += len(d2) > 0
                hit += bool(set(d2.tolist()) & {2, 3, 4})
            r2gap.append(Bm["r2"] - A["r2"])
        res["settings"][key] = {"n": n, "strength": s if name == "nonlinear" else None,
                                **{k.replace(" ", "_"): c / M for k, c in counts.items()},
                                **{k.replace(" ", "_") + "_ci95": wilson(c, M) for k, c in counts.items()},
                                "flag_any_1rank": flag1 / M, "flag_any_2rank": flag2 / M,
                                "flag_any_2rank_ci95": wilson(flag2, M),
                                "tool_listed_2rank": listed / M, "tool_listed_2rank_ci95": wilson(listed, M),
                                "disagree_n": dis, "disagree_hits_missed": (hit / dis) if dis else None,
                                "r2_gap": mean_ci(r2gap)}
        res["settings"][key] = {k: v for k, v in res["settings"][key].items() if v is not None}
    return res


ROUNDS = {"R1": round1, "R2": round2, "R3": round3, "R4": round4}


def _own_sha():
    try:
        import hashlib
        with open(__file__, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except Exception:
        return None


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.floating, float)):
        return round(float(o), 6)
    if isinstance(o, np.integer):
        return int(o)
    return o


def main(argv):
    global SCALE
    if "--scale" in argv:
        SCALE = float(argv[argv.index("--scale") + 1])
    which = [a for a in argv if a in ROUNDS] or list(ROUNDS)
    out = {"seed": SEED, "scale": SCALE, "code_sha256": _own_sha(), "results": {}}
    for k in which:
        t0 = time.time()
        r = ROUNDS[k](np.random.default_rng([SEED, int(k[1])]))
        r["seconds"] = round(time.time() - t0, 1)
        out["results"][k] = _clean(r)
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
