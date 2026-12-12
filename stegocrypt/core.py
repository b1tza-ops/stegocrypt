"""StegoCrypt v3.1 core.

Pipeline
--------
hide:   payload -> pack -> zlib -> AES-256-GCM (key from Argon2id) -> matrix-embedded into the
        LSBs of high-energy pixels, with the rest of the frame filled with random padding
reveal: salt -> Argon2id -> try both regions x stealth levels -> syndrome decode -> GCM decrypt

Pixel selection (DCT energy)
----------------------------
The cover is split into 8x8 blocks, ranked by the AC energy of each block's orthonormal DCT.
Only the top half (the busiest, most textured blocks) is ever written to. By Parseval's
theorem that energy is  sum(x^2) - (sum x)^2 / 64,  so it's computed exactly in integers and
the ranking is bit-identical on every machine. Ranking uses the image with all LSBs cleared,
so embedding can't change which blocks are picked.

Layout
------
- Salt (16 bytes): plain LSBs of the highest-energy block, fixed order.
- Every other selected slot is split into two equal REGIONS by a permutation seeded from the
  salt (public, so both passwords agree on it).
- The real payload goes into a randomly chosen region; an optional decoy goes into the other.
  Each region is read in an order shuffled by that password's own Argon2id-derived seed.
- Each region is ALWAYS completely filled: nonce | length | ciphertext | random padding.
  An empty region is pure random padding. So the image looks the same whether it holds
  10 bytes or the maximum, and whether or not a decoy exists.

Matrix embedding
----------------
Bits are written with a Hamming(2^k - 1, k) syndrome code: k message bits per group of
n = 2^k - 1 slots, changing at most ONE slot per group (expected n/(n+1) changes).
Stealth levels trade capacity for fewer changes:
    normal k=3:  3 bits / 7 slots,  ~12.5% of slots flipped
    high   k=4:  4 bits / 15 slots, ~6.3%
    max    k=5:  5 bits / 31 slots, ~3.1%
    ghost  k=6:  6 bits / 63 slots, ~1.6%
k isn't stored anywhere; reveal just tries each level.
"""
from __future__ import annotations

import hashlib
import os
import secrets
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from argon2.low_level import Type, hash_secret_raw
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from PIL import Image, ImageOps

VERSION = "3.2.0"
AAD_PREFIX = b"StegoCrypt-v3.2"
MAX_UNPACKED = 256 * 1024 * 1024     # refuse to inflate payloads beyond this (zip-bomb guard)
SALT_LEN, NONCE_LEN, LEN_LEN, TAG_LEN = 16, 12, 4, 16
SALT_BITS = SALT_LEN * 8
HEADER_BITS = (NONCE_LEN + LEN_LEN) * 8
PACK_OVERHEAD = 3

KDF_TIME, KDF_MEMORY_KIB, KDF_LANES = 3, 64 * 1024, 4

STEALTH = {"normal": 3, "high": 4, "max": 5, "ghost": 6}
DEFAULT_STEALTH = "ghost"

KIND_TEXT, KIND_FILE = 0, 1


class StegoError(Exception):
    """Something the user should see: bad image, too small, wrong password, etc."""


@dataclass
class Payload:
    kind: int
    data: bytes
    name: str = ""

    @classmethod
    def text(cls, s: str) -> "Payload":
        return cls(KIND_TEXT, s.encode("utf-8"))

    @classmethod
    def file(cls, path: str | Path) -> "Payload":
        p = Path(path)
        return cls(KIND_FILE, p.read_bytes(), p.name)

    def as_text(self) -> str:
        return self.data.decode("utf-8", errors="replace")


@dataclass
class HideResult:
    out_path: Path
    stealth: str
    capacity_bytes: int          # per region (the most one payload can be)
    payload_bytes: int           # packed size of the real payload
    decoy_bytes: int | None
    slots_used: int              # LSB slots in the frame
    bits_changed: int            # LSBs that actually flipped
    analysis: dict = field(default_factory=dict)   # filled by hide(..., analyse=True)

    @property
    def change_rate(self) -> float:
        return self.bits_changed / max(1, self.slots_used)


# ---------------------------------------------------------------- image helpers

def _load(path: str | Path) -> tuple[np.ndarray, np.ndarray | None]:
    try:
        im = Image.open(path)
        im.load()
        # Phone photos store rotation in EXIF. Apply it, or the output (which has no EXIF) comes out sideways.
        im = ImageOps.exif_transpose(im)
    except Exception as e:  # noqa: BLE001
        raise StegoError(f"Couldn't open image: {e}") from e
    if im.mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
        # 16/32-bit greyscale: convert("RGB") would clip everything above 255 to white
        a = np.array(im).astype(np.float64)
        lo, hi = (0.0, 65535.0) if im.mode.startswith("I;16") else (float(a.min()), float(a.max()))
        a = np.clip((a - lo) / max(hi - lo, 1e-9) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        im = Image.fromarray(a, "L")
    alpha = None
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        arr = np.array(im.convert("RGBA"))
        alpha, rgb = arr[..., 3].copy(), arr[..., :3].copy()
    else:
        rgb = np.array(im.convert("RGB"))
    return np.ascontiguousarray(rgb), alpha


def _save(path: Path, rgb: np.ndarray, alpha: np.ndarray | None) -> None:
    if alpha is not None:
        Image.fromarray(np.dstack([rgb, alpha]), "RGBA").save(path, "PNG")
    else:
        Image.fromarray(rgb, "RGB").save(path, "PNG")


# ---------------------------------------------------------------- slot selection

def _block_energy(rgb: np.ndarray) -> np.ndarray:
    h8, w8 = rgb.shape[0] // 8 * 8, rgb.shape[1] // 8 * 8
    if h8 == 0 or w8 == 0:
        raise StegoError("Image is too small (needs to be at least 8x8 pixels).")
    m = (rgb[:h8, :w8] & 0xFE).astype(np.int64)
    luma = (77 * m[..., 0] + 150 * m[..., 1] + 29 * m[..., 2]) >> 8
    blocks = luma.reshape(h8 // 8, 8, w8 // 8, 8)
    s1 = blocks.sum(axis=(1, 3))
    s2 = (blocks * blocks).sum(axis=(1, 3))
    return 64 * s2 - s1 * s1


def _ranked_slots(rgb: np.ndarray) -> np.ndarray:
    energy = _block_energy(rgb)
    _, bw = energy.shape
    flat_e = energy.reshape(-1)
    order = np.lexsort((np.arange(flat_e.size), -flat_e))
    keep = order[: max(1, flat_e.size // 2)]
    keep = keep[flat_e[keep] > 0]
    if keep.size == 0:
        raise StegoError("Image has no texture to hide data in (it's a flat colour). Use a photo.")
    by, bx = np.divmod(keep, bw)
    dy, dx = np.divmod(np.arange(64), 8)
    W = rgb.shape[1]
    pix = (by[:, None] * 8 + dy[None, :]) * W + (bx[:, None] * 8 + dx[None, :])
    return (pix[:, :, None] * 3 + np.arange(3)[None, None, :]).reshape(-1)


def _keyed_perm(key: bytes, n: int) -> np.ndarray:
    """Permutation of range(n) defined only by SHAKE-256(key): portable across machines,
    OSes and library versions (numpy's Generator streams are not guaranteed to be)."""
    sort_keys = np.frombuffer(hashlib.shake_256(key).digest(8 * n), dtype="<u8") if n else np.zeros(0, "<u8")
    return np.argsort(sort_keys, kind="stable")


def _regions(slots: np.ndarray, salt: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Split the non-salt slots into two equal regions, using a salt-derived (public) shuffle."""
    rest = slots[SALT_BITS:]
    mixed = rest[_keyed_perm(b"stegocrypt/regions/" + salt, rest.size)]
    half = mixed.size // 2
    return mixed[:half], mixed[half: 2 * half]


def _region_order(region: np.ndarray, seed: bytes, rid: int) -> np.ndarray:
    return region[_keyed_perm(b"stegocrypt/order/" + bytes([rid]) + seed, region.size)]


def _derive(password: str, salt: bytes) -> tuple[bytes, bytes]:
    if not password:
        raise StegoError("Password can't be empty.")
    k = hash_secret_raw(password.encode("utf-8"), salt, time_cost=KDF_TIME,
                        memory_cost=KDF_MEMORY_KIB, parallelism=KDF_LANES,
                        hash_len=64, type=Type.ID)
    return k[:32], k[32:]


# ---------------------------------------------------------------- matrix embedding

def _frame_bits(n_slots: int, k: int) -> int:
    return (n_slots // (2 ** k - 1)) * k


def _region_capacity(n_slots: int, k: int) -> int:
    return max(0, _frame_bits(n_slots, k) // 8 - NONCE_LEN - LEN_LEN - TAG_LEN - PACK_OVERHEAD)


def _me_embed(flat: np.ndarray, order: np.ndarray, bits: np.ndarray, k: int) -> int:
    """Hamming syndrome coding: make each n-slot group's syndrome equal its k message bits."""
    n = 2 ** k - 1
    groups = bits.size // k
    blk = order[: groups * n].reshape(groups, n)
    c = (flat[blk] & 1).astype(np.int64)
    syndrome = np.bitwise_xor.reduce(c * np.arange(1, n + 1), axis=1)
    target = (bits[: groups * k].reshape(groups, k).astype(np.int64) << np.arange(k - 1, -1, -1)).sum(axis=1)
    diff = syndrome ^ target
    rows = np.nonzero(diff)[0]
    flat[blk[rows, diff[rows] - 1]] ^= 1
    return int(rows.size)


def _me_extract(flat: np.ndarray, order: np.ndarray, k: int, nbits: int) -> np.ndarray:
    n = 2 ** k - 1
    groups = -(-nbits // k)
    blk = order[: groups * n].reshape(groups, n)
    c = (flat[blk] & 1).astype(np.int64)
    syndrome = np.bitwise_xor.reduce(c * np.arange(1, n + 1), axis=1)
    return ((syndrome[:, None] >> np.arange(k - 1, -1, -1)) & 1).reshape(-1)[:nbits].astype(np.uint8)


def _bits(b: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(b, dtype=np.uint8))


def _bytes(bits: np.ndarray) -> bytes:
    return np.packbits(bits.astype(np.uint8)).tobytes()


# ---------------------------------------------------------------- payload packing

def _pack(p: Payload) -> bytes:
    name = p.name.encode("utf-8")[:1024]
    return zlib.compress(struct.pack(">BH", p.kind, len(name)) + name + p.data, 9)


def _unpack(blob: bytes) -> Payload:
    d = zlib.decompressobj()
    raw = d.decompress(blob, MAX_UNPACKED)
    if d.unconsumed_tail or not d.eof:
        raise StegoError(f"Hidden payload would expand to more than {MAX_UNPACKED // 2**20} MB. Refusing (possible zip bomb).")
    kind, nlen = struct.unpack(">BH", raw[:3])
    return Payload(kind, raw[3 + nlen:], raw[3:3 + nlen].decode("utf-8", errors="replace"))


def packed_size(p: Payload) -> int:
    return len(_pack(p))


def _aad(salt: bytes, len_b: bytes, k: int) -> bytes:
    return AAD_PREFIX + salt + len_b + bytes([k])


# ---------------------------------------------------------------- public API

def capacity(cover: str | Path, stealth: str = DEFAULT_STEALTH) -> int:
    """Max packed payload bytes for ONE message (real or decoy) at this stealth level."""
    rgb, _ = _load(cover)
    return _capacity_from_slots(_ranked_slots(rgb).size, stealth)


def capacities(cover: str | Path) -> dict[str, int]:
    rgb, _ = _load(cover)
    n = _ranked_slots(rgb).size
    return {s: _capacity_from_slots(n, s) for s in STEALTH}


def _capacity_from_slots(n_slots: int, stealth: str) -> int:
    region = max(0, n_slots - SALT_BITS) // 2
    return _region_capacity(region, STEALTH[stealth])


def hide(cover: str | Path, payload: Payload, password: str, out: str | Path, *,
         stealth: str = DEFAULT_STEALTH, decoy: Payload | None = None,
         decoy_password: str | None = None, analyse: bool = False) -> HideResult:
    if stealth not in STEALTH:
        raise StegoError(f"Unknown stealth level '{stealth}'. Use one of: {', '.join(STEALTH)}.")
    if decoy is not None:
        if not decoy_password:
            raise StegoError("The decoy needs its own password.")
        if decoy_password == password:
            raise StegoError("The decoy password must be different from the real one.")
    k = STEALTH[stealth]

    rgb, alpha = _load(cover)
    original = rgb.copy() if analyse else None
    slots = _ranked_slots(rgb)
    cap = _capacity_from_slots(slots.size, stealth)

    items = [(_pack(payload), password)]
    if decoy is not None:
        items.append((_pack(decoy), decoy_password))
    for i, (plain, _) in enumerate(items):
        if len(plain) > cap:
            who = "Message" if i == 0 else "Decoy"
            raise StegoError(f"{who} is {len(plain):,} bytes after compression, but at '{stealth}' stealth "
                             f"this image fits {cap:,} per message. Use a bigger/busier image or a lower stealth level.")

    salt = os.urandom(SALT_LEN)
    regions = _regions(slots, salt)
    # real payload lands in a random region; the decoy (or padding) gets the other
    real_rid = secrets.randbelow(2)
    assignment = {real_rid: items[0]}
    if len(items) == 2:
        assignment[1 - real_rid] = items[1]

    flat = rgb.reshape(-1)
    salt_slots = slots[:SALT_BITS]
    before = flat[salt_slots] & 1
    flat[salt_slots] = (flat[salt_slots] & 0xFE) | _bits(salt)
    changed = int(np.count_nonzero(before != (flat[salt_slots] & 1)))
    used = SALT_BITS

    for rid, region in enumerate(regions):
        nbits = _frame_bits(region.size, k)
        pad_bytes = -(-nbits // 8)
        if rid in assignment:
            plain, pw = assignment[rid]
            key, seed = _derive(pw, salt)
            order = _region_order(region, seed, rid)
            nonce = os.urandom(NONCE_LEN)
            len_b = struct.pack(">I", len(plain) + TAG_LEN)
            ct = AESGCM(key).encrypt(nonce, plain, _aad(salt, len_b, k))
            stream = nonce + len_b + ct
            stream += os.urandom(pad_bytes - len(stream))
        else:
            order, stream = region, os.urandom(pad_bytes)     # pure padding
        changed += _me_embed(flat, order, _bits(stream)[:nbits], k)
        used += (nbits // k) * (2 ** k - 1)

    out = Path(out)
    if out.suffix.lower() != ".png":
        out = out.with_suffix(".png")
    _save(out, rgb, alpha)

    res = HideResult(out, stealth, cap, len(items[0][0]),
                     len(items[1][0]) if len(items) == 2 else None, used, changed)
    if analyse:
        from .analysis import compare
        res.analysis = compare(original, rgb)
    return res


def reveal(stego: str | Path, password: str) -> Payload:
    rgb, _ = _load(stego)
    slots = _ranked_slots(rgb)
    flat = rgb.reshape(-1)
    fail = StegoError("Nothing found. Wrong password, or the image was re-saved, resized or "
                      "converted to JPEG after hiding.")
    if slots.size < SALT_BITS + 2 * HEADER_BITS:
        raise fail

    salt = _bytes(flat[slots[:SALT_BITS]] & 1)
    key, seed = _derive(password, salt)
    for rid, region in enumerate(_regions(slots, salt)):
        order = _region_order(region, seed, rid)
        for k in STEALTH.values():
            frame = _frame_bits(region.size, k)
            if frame < HEADER_BITS + TAG_LEN * 8:
                continue
            head = _bytes(_me_extract(flat, order, k, HEADER_BITS))
            nonce, len_b = head[:NONCE_LEN], head[NONCE_LEN:]
            ct_len = struct.unpack(">I", len_b)[0]
            if ct_len < TAG_LEN or HEADER_BITS + ct_len * 8 > frame:
                continue
            ct = _bytes(_me_extract(flat, order, k, HEADER_BITS + ct_len * 8))[NONCE_LEN + LEN_LEN:]
            try:
                plain = AESGCM(key).decrypt(nonce, ct, _aad(salt, len_b, k))
            except InvalidTag:
                continue
            try:
                return _unpack(plain)
            except StegoError:
                raise
            except Exception as e:  # noqa: BLE001
                raise StegoError(f"Decrypted, but the payload is corrupt: {e}") from e
    raise fail
