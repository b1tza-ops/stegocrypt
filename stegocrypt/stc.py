"""Syndrome-trellis codes (Filler, Judas & Fridrich, 2011) and the HILL cost function.

STC in one paragraph
--------------------
Every pixel value gets a cost: how suspicious it would be to change it. The receiver reads a
message as the syndrome  m = H . y  of the stego LSBs y, where H is a sparse, banded
parity-check matrix built from a small random h x w submatrix ("H-hat"). The sender has to pick
the LSB vector y that satisfies H . y = m while changing the cheapest set of pixels. Because H is
banded, that search is a shortest path through a trellis with 2^h states per step, which the
Viterbi algorithm solves exactly. The receiver never needs the costs, only H and the LSBs, so
the costs can be anything the sender likes, computed from the original cover.

HILL costs (Li, Wang, Huang & Li, 2014)
-----------------------------------------
1. High-pass filter the channel with the KB kernel, so you're looking at texture/noise, not content.
2. Average |residual| over 3x3, and cost = 1 / that, so busy areas are cheap and smooth ones expensive.
3. Spread the costs with a 15x15 average, so changes cluster in textured regions, not on edges.
"""
from __future__ import annotations

import hashlib

import numpy as np
from numba import njit

H = 7                      # constraint height: 128 trellis states. h=7 is within a few % of the bound.
_KB = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float64) / 4.0


# ---------------------------------------------------------------- H-hat

def make_hhat(key: bytes, w: int, h: int = H) -> np.ndarray:
    """h x w submatrix, stored as w column integers. Top and bottom bits always set (good codes need both)."""
    raw = np.frombuffer(hashlib.shake_256(b"stegocrypt/stc/hhat/" + key + w.to_bytes(4, "big")).digest(4 * w),
                        dtype="<u4").astype(np.int64)
    return (raw & ((1 << h) - 1)) | 1 | (1 << (h - 1))


# ---------------------------------------------------------------- Viterbi

@njit(cache=True)
def _embed(x, rho, m, hhat, h):
    n_m = m.size
    w = hhat.size
    n = n_m * w
    S = 1 << h
    words = (S + 63) // 64
    inf = np.inf
    wght = np.full(S, inf)
    wght[0] = 0.0
    neww = np.empty(S)
    path = np.zeros((n, words), dtype=np.uint64)

    idx = 0
    for k in range(n_m):
        rem = n_m - k
        mask = (1 << rem) - 1 if rem < h else S - 1
        for j in range(w):
            col = hhat[j] & mask
            r = rho[idx]
            if x[idx] == 1:
                c0, c1 = r, 0.0        # y=0 would change this pixel
            else:
                c0, c1 = 0.0, r        # y=1 would change it
            for s in range(S):
                a = wght[s] + c0
                b = wght[s ^ col] + c1
                if b < a:
                    neww[s] = b
                    path[idx, s >> 6] |= np.uint64(1) << np.uint64(s & 63)
                else:
                    neww[s] = a
            for s in range(S):
                wght[s] = neww[s]
            idx += 1
        # shift out the finished syndrome bit; only states whose low bit matches m[k] survive
        half = S >> 1
        for s in range(half):
            neww[s] = wght[2 * s + m[k]]
        for s in range(half, S):
            neww[s] = inf
        for s in range(S):
            wght[s] = neww[s]

    total = wght[0]
    y = np.empty(n, dtype=np.uint8)
    state = 0
    idx = n - 1
    for k in range(n_m - 1, -1, -1):
        state = 2 * state + m[k]
        rem = n_m - k
        mask = (1 << rem) - 1 if rem < h else S - 1
        for j in range(w - 1, -1, -1):
            bit = (path[idx, state >> 6] >> np.uint64(state & 63)) & np.uint64(1)
            y[idx] = np.uint8(bit)
            if bit:
                state ^= hhat[j] & mask
            idx -= 1
    return y, total


@njit(cache=True)
def _extract(y, n_m, hhat, h):
    w = hhat.size
    S = 1 << h
    m = np.empty(n_m, dtype=np.uint8)
    state = 0
    idx = 0
    for k in range(n_m):
        rem = n_m - k
        mask = (1 << rem) - 1 if rem < h else S - 1
        for j in range(w):
            if y[idx]:
                state ^= hhat[j] & mask
            idx += 1
        m[k] = state & 1
        state >>= 1
    return m


def embed(cover_lsb: np.ndarray, costs: np.ndarray, msg: np.ndarray, w: int, key: bytes) -> np.ndarray:
    """Return the new LSBs for the first len(msg)*w slots, minimising total cost of changes."""
    n = msg.size * w
    if n > cover_lsb.size:
        raise ValueError("message too long for these slots")
    y, total = _embed(np.ascontiguousarray(cover_lsb[:n], dtype=np.uint8),
                      np.ascontiguousarray(costs[:n], dtype=np.float64),
                      np.ascontiguousarray(msg, dtype=np.uint8), make_hhat(key, w), H)
    if not np.isfinite(total):
        raise ValueError("no valid embedding (all paths blocked)")
    return y


def extract(stego_lsb: np.ndarray, n_bits: int, w: int, key: bytes) -> np.ndarray:
    return _extract(np.ascontiguousarray(stego_lsb[: n_bits * w], dtype=np.uint8), n_bits, make_hhat(key, w), H)


# ---------------------------------------------------------------- HILL costs

def _box(a: np.ndarray, k: int) -> np.ndarray:
    """k x k mean filter with reflected edges, via an integral image."""
    p = k // 2
    pad = np.pad(a, p, mode="reflect") if min(a.shape) > p else np.pad(a, p, mode="edge")
    c = np.zeros((pad.shape[0] + 1, pad.shape[1] + 1))
    c[1:, 1:] = pad.cumsum(0).cumsum(1)
    h, w = a.shape
    return (c[k:k + h, k:k + w] - c[:h, k:k + w] - c[k:k + h, :w] + c[:h, :w]) / (k * k)


def _conv3(a: np.ndarray, kern: np.ndarray) -> np.ndarray:
    pad = np.pad(a, 1, mode="reflect") if min(a.shape) > 1 else np.pad(a, 1, mode="edge")
    h, w = a.shape
    out = np.zeros((h, w))
    for dy in range(3):
        for dx in range(3):
            if kern[dy, dx]:
                out += kern[dy, dx] * pad[dy:dy + h, dx:dx + w]
    return out


def hill_costs(rgb: np.ndarray) -> np.ndarray:
    """Per-value embedding cost, shape (H, W, 3). Low = textured = safe to change."""
    out = np.empty(rgb.shape, dtype=np.float64)
    for c in range(3):
        x = rgb[..., c].astype(np.float64)
        xi = _box(np.abs(_conv3(x, _KB)), 3)
        out[..., c] = _box(1.0 / (xi + 1e-10), 15)
    return out
