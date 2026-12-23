"""Paired descriptive contrasts over verified G13 cases, grouped by nominal optics."""

from collections import defaultdict
from itertools import product
from statistics import fmean


def usable(outcome):
    """Require both fields to converge and meet the ray floor. Keep mechanical misses."""
    if outcome is not None and "aperture" not in outcome["failed"]:
        return outcome["worst_um"]


def _delta(left, right):
    passed = int(bool(left and left["meets"])) - int(bool(right and right["meets"]))
    a, b = usable(left), usable(right)
    return passed, None if a is None or b is None else a - b


def _summary(sample, resampled):
    values = [v for v in sample if v is not None]
    ordered = sorted(v for v in resampled if v is not None)
    n = len(ordered)
    interval = [ordered[(n * r - 1) // 40] for r in (1, 39)] if n else None
    return {"pairs": len(values), "delta": fmean(values) if values else None,
            "defined_draws": n, "percentiles": interval}


def paired(cases, left, right):
    """Draw complete wavelength blocks with replacement separately within each family."""
    families = defaultdict(lambda: defaultdict(list))
    diffs = []
    for case in cases:
        runs = case["runs"]
        diff = _delta(runs[left]["outcome"], runs[right]["outcome"])
        diffs.append(diff)
        families[case["spec"]["source"]][case["wavelength_nm"]].append(diff)

    # The two families have at most three wavelengths each, so enumerate
    # all ordered draws. Include each lesson and replica in a selected block.
    samples = [product(blocks.values(), repeat=len(blocks)) for blocks in families.values()]
    success, rms = [], []
    if diffs:
        for draw in product(*samples):
            pairs = [pair for family in draw for block in family for pair in block]
            success.append(fmean(d for d, _ in pairs))
            values = [d for _, d in pairs if d is not None]
            rms.append(fmean(values) if values else None)

    rates = [d for d, _ in diffs]
    return {"left": left, "right": right, "left_only": rates.count(1),
            "right_only": rates.count(-1), "draws": len(success),
            "blocks": {k: len(v) for k, v in families.items()},
            "success": _summary(rates, success),
            "worst_um": _summary([d for _, d in diffs], rms)}
