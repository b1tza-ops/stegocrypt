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
import sys

import numpy as np
from numba import njit, prange

H = 7                      # constraint height: 128 trellis states. h=7 is within a few % of the bound.
CHUNK_SLOTS = 1 << 20      # code each ~1M slots separately: bounds trellis memory (~16 MB) on huge photos
COST_CAP = 1e6             # "never change unless forced"; also keeps the box-filter sums numerically exact

# Numba's on-disk cache needs the .py source next to it, which frozen apps (PyInstaller) don't have.
_CACHE = not getattr(sys, "frozen", False)


def _jit(fn):
    # nogil: the trellis runs for seconds on big photos; releasing the GIL keeps the GUI responsive
    return njit(cache=_CACHE, nogil=True)(fn)
_KB = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float64) / 4.0


# ---------------------------------------------------------------- H-hat

def make_hhat(key: bytes, w: int, h: int = H) -> np.ndarray:
    """h x w submatrix, stored as w column integers. Top and bottom bits always set (good codes need both)."""
    raw = np.frombuffer(hashlib.shake_256(b"stegocrypt/stc/hhat/" + key + w.to_bytes(4, "big")).digest(4 * w),
                        dtype="<u4").astype(np.int64)
    return (raw & ((1 << h) - 1)) | 1 | (1 << (h - 1))


# ---------------------------------------------------------------- Viterbi

@_jit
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


@_jit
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


def _chunk_bits(w: int) -> int:
    return max(1, CHUNK_SLOTS // w)


def embed(cover_lsb: np.ndarray, costs: np.ndarray, msg: np.ndarray, w: int, key: bytes) -> np.ndarray:
    """Return the new LSBs for the first len(msg)*w slots, minimising total cost of changes.
    The message is coded in independent chunks of CHUNK_SLOTS slots."""
    n = msg.size * w
    if n > cover_lsb.size:
        raise ValueError("message too long for these slots")
    hhat, cb = make_hhat(key, w), _chunk_bits(w)
    msg = np.ascontiguousarray(msg, dtype=np.uint8)
    y = np.empty(n, dtype=np.uint8)
    for start in range(0, msg.size, cb):
        end = min(msg.size, start + cb)
        sl = slice(start * w, end * w)
        yc, total = _embed(np.ascontiguousarray(cover_lsb[sl], dtype=np.uint8),
                           np.ascontiguousarray(costs[sl], dtype=np.float64), msg[start:end], hhat, H)
        if not np.isfinite(total):
            raise ValueError("no valid embedding (all paths blocked)")
        y[sl] = yc
    return y


def extract(stego_lsb: np.ndarray, n_bits: int, w: int, key: bytes) -> np.ndarray:
    """First n_bits of the message. Any prefix decodes correctly: masking only drops bits past the end."""
    hhat, cb = make_hhat(key, w), _chunk_bits(w)
    out = np.empty(n_bits, dtype=np.uint8)
    for start in range(0, n_bits, cb):
        end = min(n_bits, start + cb)
        out[start:end] = _extract(np.ascontiguousarray(stego_lsb[start * w: end * w], dtype=np.uint8),
                                  end - start, hhat, H)
    return out


# ---------------------------------------------------------------- keyed permutation

@njit(cache=_CACHE, nogil=True, parallel=True)
def _feistel(n, keys, out):
    """out[i] = P(i) for a keyed Feistel permutation of range(n) (cycle-walking). O(n), no sort."""
    bits = 2
    while (1 << bits) < n:
        bits += 1
    if bits % 2:
        bits += 1
    half = bits // 2
    mask = (np.uint64(1) << np.uint64(half)) - np.uint64(1)
    sh = np.uint64(half)
    for i in prange(n):                 # every element is independent: use all cores
        x = np.uint64(i)
        while True:
            L = x >> sh
            R = x & mask
            for r in range(keys.size):
                z = R ^ keys[r]                        # splitmix64 finaliser as the round function
                z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
                z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
                z = z ^ (z >> np.uint64(31))
                L, R = R, L ^ (z & mask)
            x = (L << sh) | R
            if x < np.uint64(n):
                break
        out[i] = x


def keyed_perm(key: bytes, n: int) -> np.ndarray:
    """Permutation of range(n), defined only by SHAKE-256(key) and fixed integer maths:
    identical on every machine and library version. int32 to halve memory on big photos."""
    if n >= 2 ** 31:
        raise ValueError("too many slots")
    keys = np.frombuffer(hashlib.shake_256(b"stegocrypt/feistel/" + key).digest(6 * 8), dtype="<u8").copy()   # 6 rounds
    out = np.empty(n, dtype=np.int32)
    if n:
        _feistel(n, keys, out)
    return out


# ---------------------------------------------------------------- HILL costs

def _box(a: np.ndarray, k: int) -> np.ndarray:
    """k x k mean filter with reflected edges. Separable running sums (rows, then columns)
    keep every partial sum small, so the result stays accurate next to huge flat-area costs."""
    p = k // 2
    pad = np.pad(a, p, mode="reflect") if min(a.shape) > p else np.pad(a, p, mode="edge")
    h, w = a.shape
    c = np.zeros((pad.shape[0], pad.shape[1] + 1))
    np.cumsum(pad, axis=1, out=c[:, 1:])
    rows = c[:, k:k + w] - c[:, :w]                       # horizontal window sums
    c = np.zeros((rows.shape[0] + 1, w))
    np.cumsum(rows, axis=0, out=c[1:])
    return (c[k:k + h] - c[:h]) / (k * k)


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
    """Per-value embedding cost, shape (H, W, 3), float32. Low = textured = safe to change."""
    out = np.empty(rgb.shape, dtype=np.float32)
    for c in range(3):
        x = rgb[..., c].astype(np.float64)
        xi = _box(np.abs(_conv3(x, _KB)), 3)
        out[..., c] = _box(np.minimum(1.0 / (xi + 1e-10), COST_CAP), 15)
    return out
