"""RS steganalysis (Fridrich, Goljan & Du, 2001).

RS analysis estimates what fraction of an image's pixels carry LSB-replaced data. It
compares how "noisy" small pixel groups become when their LSBs are flipped one way vs the
other. Clean natural images respond symmetrically; LSB embedding breaks that symmetry in
a predictable way, and the size of the break estimates the embedding rate p.

It's a classic, well-understood detector, which makes it a good sanity check: if RS can't
tell your output from the original, casual analysis won't either. Modern ML-based
steganalysis is stronger, so a "low" result here is necessary, not sufficient.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

CHANNELS = ("R", "G", "B")


def _flip_pos(v: np.ndarray) -> np.ndarray:    # F1:  0<->1, 2<->3, ...
    return v ^ 1


def _flip_neg(v: np.ndarray) -> np.ndarray:    # F-1: -1<->0, 1<->2, 3<->4, ...
    return ((v + 1) ^ 1) - 1


def _rs_counts(groups: np.ndarray) -> tuple[float, float, float, float]:
    def smooth(g):
        return np.abs(np.diff(g, axis=1)).sum(axis=1)
    base = smooth(groups)
    gp = groups.copy(); gp[:, 1:3] = _flip_pos(gp[:, 1:3])      # mask M = [0 1 1 0]
    gm = groups.copy(); gm[:, 1:3] = _flip_neg(gm[:, 1:3])      # mask -M
    fp, fm = smooth(gp), smooth(gm)
    return (fp > base).mean(), (fp < base).mean(), (fm > base).mean(), (fm < base).mean()


def rs_rate(channel: np.ndarray) -> float:
    """Estimated fraction of pixels in this channel carrying embedded LSBs (0..1)."""
    h, w = channel.shape
    w4 = w // 4 * 4
    if w4 == 0 or h == 0:
        return 0.0
    g = channel[:, :w4].astype(np.int32).reshape(-1, 4)
    if len(g) < 64:                  # too few pixel groups for a meaningful estimate
        return 0.0
    rm, sm, rnm, snm = _rs_counts(g)
    r1, s1, rn1, sn1 = _rs_counts(g ^ 1)        # same stats with every LSB flipped
    d0, d1 = rm - sm, r1 - s1
    dn0, dn1 = rnm - snm, rn1 - sn1
    a, b, c = 2 * (d1 + d0), dn0 - dn1 - d1 - 3 * d0, d0 - dn0
    if abs(a) < 1e-12:
        if abs(b) < 1e-12:
            return 0.0
        z = -c / b
    else:
        disc = max(0.0, b * b - 4 * a * c)      # tiny negatives = rounding at very high rates
        roots = ((-b + np.sqrt(disc)) / (2 * a), (-b - np.sqrt(disc)) / (2 * a))
        ps = [r / (r - 0.5) for r in roots if abs(r - 0.5) > 1e-12]
        if len(ps) == 2 and min(ps) > 0.8:        # near-total embedding: both roots converge on ~1
            return 1.0
        z = min(roots, key=abs)
    if abs(z - 0.5) < 1e-12:
        return 1.0
    return float(np.clip(z / (z - 0.5), 0.0, 1.0))


def rs_rates(rgb: np.ndarray) -> dict[str, float]:
    return {c: rs_rate(rgb[..., i]) for i, c in enumerate(CHANNELS)}


def analyse(path: str | Path) -> dict:
    """RS estimate for a single image (no original to compare against)."""
    from .core import _load          # same loader as hide/reveal: clean errors, EXIF, 16-bit
    rgb, _, _ = _load(path)
    rates = rs_rates(rgb)
    worst = max(rates.values())
    return {"rates": rates, "max": worst, "verdict": _verdict_single(worst)}


def compare(original: np.ndarray, stego: np.ndarray) -> dict:
    """RS estimate before vs after hiding. The increase is what an analyst could see."""
    before, after = rs_rates(original), rs_rates(stego)
    delta = max(after[c] - before[c] for c in CHANNELS)
    return {"before": before, "after": after, "delta": delta, "verdict": _verdict_delta(delta)}


def _verdict_delta(d: float) -> str:
    if d < 0.02:
        return "low"        # within RS's normal noise on clean images
    if d < 0.06:
        return "moderate"
    return "high"


def _verdict_single(p: float) -> str:
    # Clean photos usually read 0-5% (RS has natural noise); heavy LSB embedding reads well above 10%.
    if p < 0.05:
        return "low"
    if p < 0.12:
        return "moderate"
    return "high"


VERDICT_TEXT = {
    "low": "Low: RS analysis can't meaningfully tell this from a clean image.",
    "moderate": "Moderate: a careful RS test shows a small anomaly. Use a higher stealth level or a busier image.",
    "high": "High: RS analysis flags this image. Use a higher stealth level, a bigger image, or a busier photo.",
}
