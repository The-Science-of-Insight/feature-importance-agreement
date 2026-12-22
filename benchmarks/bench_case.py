"""Benchmark case for attribution_agreement_audit: make(n, rng) returns a zero-argument call to time."""
import numpy as np

import feature_importance_agreement as tool

SIZES = {"small": 50, "large": 200}


def make(n, rng):
    f = 20
    imp = rng.gamma(2.0, 1.0, (n, f))
    return lambda: tool.audit(imp, imp + rng.gamma(1.0, 0.2, (n, f)))
