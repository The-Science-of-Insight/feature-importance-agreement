# feature-importance-agreement

[![CI](https://github.com/The-Science-of-Insight/feature-importance-agreement/actions/workflows/ci.yml/badge.svg)](https://github.com/The-Science-of-Insight/feature-importance-agreement/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/soi-feature-importance-agreement.svg)](https://pypi.org/project/soi-feature-importance-agreement/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/The-Science-of-Insight/feature-importance-agreement/blob/main/LICENSE)
![Status](https://img.shields.io/badge/status-prototype%2C%20simulation--tested-orange)

**In simulation, a paired SHAP test flagged missed signal at similar accuracy.**

attribution_agreement_audit is a Python tool: given feature importances from two model families refitted on the same bootstrap resamples, and optionally per-row attributions and the data, it returns agreement scores, a one-sided paired test, a verdict (consistent, proxy substitution or families disagree), displaced features and warnings. Use it before presenting one model's SHAP ranking. Tested only in simulation.

In its case study, and in the docstring below, this tool is called `attribution_agreement_audit`. Import it as `feature_importance_agreement`.

A product of [The Science of Insight](https://github.com/The-Science-of-Insight). It came out of a published
Data science methods case study (2026-12-17): [overview](https://insight.agenticstandardmodel.ai/datascience/2026-12-17/case/) · [paper](https://insight.agenticstandardmodel.ai/datascience/2026-12-17/case/paper/) ·
[software](https://insight.agenticstandardmodel.ai/datascience/2026-12-17/case/software/) · [knowledge graph](https://insight.agenticstandardmodel.ai/datascience/2026-12-17/case/graph/).

## Install

```bash
pip install soi-feature-importance-agreement
```

numpy is the only dependency (pandas optional). Python 3.10 or newer.

## Use

```python
import feature_importance_agreement
```

```bash
feature-importance-agreement --help          # or: python -m feature_importance_agreement --help
```

| Function |
|---|
| `rankdata(v)` |
| `spearman(a, b)` |
| `kendall_tau_b(a, b)` |
| `topk_jaccard(a, b, k=TOPK)` |
| `chance_topk_jaccard(d, k=TOPK)` |
| `within_cross_units(imp_a, imp_b, metric=spearman)` |
| `signflip_pvalue(D)` |
| `correlation_groups(X, threshold=0.9)` |
| `group_importance(phi, groups)` |
| `rank_displacement(imp_a, imp_b, rng=None, n_boot=2000)` |
| `verdict(p_feature, p_group, alpha=0.05)` |
| `displaced(disp, min_ranks=2.0)` |
| `wilson(k, n, z=1.96)` |
| `audit(imp_a, imp_b, names=None, X=None, phi_a=None, phi_b=None, family_a="A", family_b="B", scores=None, k=TOPK, group_threshold=0.9, alpha=0.05, min_ranks=2.0, score_tol=0.01, seed=0)` |
| `paired_refits(X, y, families, B=30, n_eval=300, n_bg=200, seed=0)` |

## Worked example

[docs/examples/walkthrough.ipynb](examples/walkthrough.ipynb) applies the tool to data outside its case study, step by step, with outputs.

## When to trust it

Every result from this tool is scoped to the case study's simulation. The docstring below, copied verbatim from the reviewed code, says when to trust it and when not to.

```text
attribution_agreement_audit 0.1.0: do two model families tell the same feature-importance story?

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
```

## Tests

The tests re-run the case study's simulation and check every number matches the published results exactly
(same seed, same code hash), check the tool's functions agree with the investigation's, and check bad input is
refused. CI builds the wheel, installs it and tests the installed package on Python 3.10 to 3.13.

```bash
pip install -e ".[test]"
pytest                 # everything
pytest -m "not slow"   # skip the full simulation re-run
```

## Benchmarks

```bash
python benchmarks/bench.py
```

## Documentation

[https://the-science-of-insight.github.io/feature-importance-agreement/](https://the-science-of-insight.github.io/feature-importance-agreement/) (built from `docs/` with `mkdocs serve`).

## Releases

Tag `vX.Y.Z` matching the version in `pyproject.toml`; the release workflow tests the wheel and publishes it
to PyPI with trusted publishing.

## License

Apache 2.0. Copyright The Science of Insight.
