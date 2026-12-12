"""StegoCrypt v4 core: content-adaptive steganography with syndrome-trellis codes.

Pipeline
--------
hide:   payload -> pack -> zlib -> AES-256-GCM (key from Argon2id)
        -> STC-embedded into the LSBs of ALL pixel values, choosing the cheapest changes
           under HILL costs, written as +-1 changes
reveal: read LSBs in keyed order -> STC syndrome -> salt -> Argon2id -> try both regions
        x stealth levels -> GCM decrypt

Why this is stealthier than v3
------------------------------
- v3 picked the busiest half of the image, then flipped bits at random spots inside it.
- v4 gives every single pixel value a cost (HILL: low in noisy texture, huge in smooth areas)
  and the trellis coder finds the cheapest set of changes that still encodes the message.
  Changes land almost entirely in texture, and there are far fewer of them (5-7 message bits
  per change vs 2 for plain LSB).
- Changes are +-1 ("LSB matching"), not bit flips. Flipping LSBs creates the pair-of-values
  asymmetry that RS, SPA and chi-square detectors measure. +-1 doesn't.
- The receiver never needs the costs, only the LSBs and the code, so the costs don't have to be
  reproducible and the cost model can change between versions without breaking old images.

Layout
------
- All H*W*3 values are put in a public order (SHAKE-256 of the image size).
- Salt (16 bytes): STC-embedded in the first 2048 slots of that order.
- The remaining slots are split into two equal REGIONS by a salt-keyed shuffle.
- Real payload -> random region; decoy (or pure random padding) -> the other.
  Each region is read in its password's own secret order with its own secret code.
- Each region always carries a full frame: nonce | length | ciphertext | random padding.
  Size and stealth level decide the frame, never the payload, so nothing leaks.

Stealth level = relative payload (message bits per pixel value in a region):
    normal 1/4,  high 1/8,  max 1/16 (default),  ghost 1/32
"""
from __future__ import annotations

import os
import secrets
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from argon2.low_level import Type, hash_secret_raw
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from PIL import Image, ImageOps

from . import stc

VERSION = "4.1.0"
AAD_PREFIX = b"StegoCrypt-v4.1"
MAX_UNPACKED = 256 * 1024 * 1024     # refuse to inflate payloads beyond this (zip-bomb guard)
SALT_LEN, NONCE_LEN, LEN_LEN, TAG_LEN = 16, 12, 4, 16
SALT_BITS = SALT_LEN * 8
HEADER_BITS = (NONCE_LEN + LEN_LEN) * 8
PACK_OVERHEAD = 3

KDF_TIME, KDF_MEMORY_KIB, KDF_LANES = 3, 64 * 1024, 4

STEALTH = {"normal": 4, "high": 8, "max": 16, "ghost": 32}     # STC width w = 1 / relative payload
SALT_W = 16
SALT_SLOTS = SALT_BITS * SALT_W
FLAT_COST = 1e3      # HILL cost above this = essentially flat (no texture)
MAX_PIXELS = 100_000_000   # ~100 MP: beyond this, RAM use gets silly. Downscale first.
DEFAULT_STEALTH = "max"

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
    bits_changed: int            # pixel values that were changed (by +-1)
    total_values: int = 0        # every R/G/B value in the image
    textured_share: float = 0.0  # fraction of changes that landed in the cheaper (more textured) half
    analysis: dict = field(default_factory=dict)   # filled by hide(..., analyse=True)

    @property
    def value_change_rate(self) -> float:
        return self.bits_changed / max(1, self.total_values)

    @property
    def change_rate(self) -> float:
        return self.bits_changed / max(1, self.slots_used)


# ---------------------------------------------------------------- image helpers

def _load(path: str | Path) -> tuple[np.ndarray, np.ndarray | None, bytes | None]:
    try:
        im = Image.open(path)
        im.load()
        # Phone photos store rotation in EXIF. Apply it, or the output (which has no EXIF) comes out sideways.
        im = ImageOps.exif_transpose(im)
    except Exception as e:  # noqa: BLE001
        raise StegoError(f"Couldn't open image: {e}") from e
    if im.width * im.height > MAX_PIXELS:
        raise StegoError(f"Image is {im.width * im.height / 1e6:.0f} MP. Resize it to under {MAX_PIXELS // 1_000_000} MP first.")
    icc = im.info.get("icc_profile")      # keep wide-gamut (e.g. iPhone Display P3) colours correct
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
    return np.ascontiguousarray(rgb), alpha, icc


def _save(path: Path, rgb: np.ndarray, alpha: np.ndarray | None, icc: bytes | None = None) -> None:
    extra = {"icc_profile": icc} if icc else {}
    try:
        if alpha is not None:
            Image.fromarray(np.dstack([rgb, alpha]), "RGBA").save(path, "PNG", **extra)
        else:
            Image.fromarray(rgb, "RGB").save(path, "PNG", **extra)
    except OSError as e:
        raise StegoError(f"Couldn't save {path}: {e}") from e


# ---------------------------------------------------------------- layout

def _keyed_perm(key: bytes, n: int) -> np.ndarray:
    return stc.keyed_perm(key, n)


def _layout(shape: tuple) -> np.ndarray:
    """Public order of every value slot. Depends only on the image size."""
    n = int(np.prod(shape))
    return _keyed_perm(b"stegocrypt/v4/layout/" + struct.pack(">III", *shape), n)


def _regions(order: np.ndarray, salt: bytes) -> tuple[np.ndarray, np.ndarray]:
    rest = order[SALT_SLOTS:]
    mixed = rest[_keyed_perm(b"stegocrypt/v4/regions/" + salt, rest.size)]
    half = mixed.size // 2
    return mixed[:half], mixed[half: 2 * half]


def _region_order(region: np.ndarray, seed: bytes, rid: int) -> np.ndarray:
    return region[_keyed_perm(b"stegocrypt/v4/order/" + bytes([rid]) + seed, region.size)]


def _code_key(seed: bytes, rid: int) -> bytes:
    return b"region" + bytes([rid]) + seed


def _derive(password: str, salt: bytes) -> tuple[bytes, bytes]:
    if not password:
        raise StegoError("Password can't be empty.")
    k = hash_secret_raw(password.encode("utf-8"), salt, time_cost=KDF_TIME,
                        memory_cost=KDF_MEMORY_KIB, parallelism=KDF_LANES,
                        hash_len=64, type=Type.ID)
    return k[:32], k[32:]


# ---------------------------------------------------------------- embedding

def _apply(flat: np.ndarray, slots: np.ndarray, new_lsb: np.ndarray) -> int:
    """Make flat[slots] have the given LSBs using +-1 changes (LSB matching). Returns changes made."""
    cur = flat[slots]
    idx = np.nonzero((cur & 1) != new_lsb)[0]
    if idx.size == 0:
        return 0
    vals = cur[idx].astype(np.int16)
    step = np.where(np.frombuffer(os.urandom(idx.size), np.uint8) & 1, 1, -1).astype(np.int16)
    step[vals == 0], step[vals == 255] = 1, -1
    flat[slots[idx]] = (vals + step).astype(np.uint8)
    return int(idx.size)


def _frame_bits(n_slots: int, w: int) -> int:
    return n_slots // w


def _region_capacity(n_slots: int, w: int) -> int:
    return max(0, _frame_bits(n_slots, w) // 8 - NONCE_LEN - LEN_LEN - TAG_LEN - PACK_OVERHEAD)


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


def _aad(salt: bytes, len_b: bytes, w: int) -> bytes:
    return AAD_PREFIX + salt + len_b + struct.pack(">H", w)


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


def _aad(salt: bytes, len_b: bytes, w: int) -> bytes:
    return AAD_PREFIX + salt + len_b + struct.pack(">H", w)


# ---------------------------------------------------------------- public API

def _region_slots(shape: tuple) -> int:
    return max(0, int(np.prod(shape)) - SALT_SLOTS) // 2


def capacity(cover: str | Path, stealth: str = DEFAULT_STEALTH) -> int:
    """Max packed payload bytes for ONE message (real or decoy) at this stealth level."""
    rgb, _, _ = _load(cover)
    return _region_capacity(_region_slots(rgb.shape), STEALTH[stealth])


def capacities(cover: str | Path) -> dict[str, int]:
    rgb, _, _ = _load(cover)
    n = _region_slots(rgb.shape)
    return {s: _region_capacity(n, w) for s, w in STEALTH.items()}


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
    if not password:
        raise StegoError("Password can't be empty.")
    w = STEALTH[stealth]

    rgb, alpha, icc = _load(cover)
    region_n = _region_slots(rgb.shape)
    cap = _region_capacity(region_n, w)
    if cap <= 0:
        raise StegoError("Image is too small to hide anything at this stealth level.")

    items = [(_pack(payload), password)]
    if decoy is not None:
        items.append((_pack(decoy), decoy_password))
    for i, (plain, _) in enumerate(items):
        if len(plain) > cap:
            who = "Message" if i == 0 else "Decoy"
            raise StegoError(f"{who} is {len(plain):,} bytes after compression, but at '{stealth}' stealth "
                             f"this image fits {cap:,} per message. Use a bigger/busier image or a lower stealth level.")

    costs = stc.hill_costs(rgb).reshape(-1)
    if np.percentile(costs, 10) > FLAT_COST:
        raise StegoError("Image has no texture to hide data in (it's a flat colour or a simple graphic). Use a photo.")
    original = rgb.copy() if analyse else None
    flat = rgb.reshape(-1)
    order = _layout(rgb.shape)

    # salt
    salt = os.urandom(SALT_LEN)
    s_slots = order[:SALT_SLOTS]
    y = stc.embed(flat[s_slots] & 1, costs[s_slots], _bits(salt), SALT_W, b"salt")
    changed = _apply(flat, s_slots, y)
    used = SALT_SLOTS

    real_rid = secrets.randbelow(2)
    assignment = {real_rid: items[0]}
    if len(items) == 2:
        assignment[1 - real_rid] = items[1]

    jobs = []
    for rid, region in enumerate(_regions(order, salt)):
        nbits = _frame_bits(region.size, w)
        need_bytes = -(-nbits // 8)
        if rid in assignment:
            plain, pw = assignment[rid]
            key, seed = _derive(pw, salt)
            slots = _region_order(region, seed, rid)
            code = _code_key(seed, rid)
            nonce = os.urandom(NONCE_LEN)
            len_b = struct.pack(">I", len(plain) + TAG_LEN)
            stream = nonce + len_b + AESGCM(key).encrypt(nonce, plain, _aad(salt, len_b, w))
            stream += os.urandom(need_bytes - len(stream))
        else:
            slots, code, stream = region, b"padding", os.urandom(need_bytes)
        slots = slots[: nbits * w]
        jobs.append((slots, code, _bits(stream)[:nbits]))

    # the two regions are independent and the trellis releases the GIL: code them in parallel
    with ThreadPoolExecutor(max_workers=2) as ex:
        ys = list(ex.map(lambda j: stc.embed(flat[j[0]] & 1, costs[j[0]], j[2], w, j[1]), jobs))
    for (slots, _, _), y in zip(jobs, ys):
        changed += _apply(flat, slots, y)
        used += slots.size

    out = Path(out)
    if out.suffix.lower() != ".png":
        out = out.with_suffix(".png")
    _save(out, rgb, alpha, icc)

    res = HideResult(out, stealth, cap, len(items[0][0]),
                     len(items[1][0]) if len(items) == 2 else None, used, changed, flat.size)
    if analyse:
        diff = (original.reshape(-1) != flat)
        res.textured_share = float((diff & (costs < np.median(costs))).sum() / max(1, diff.sum()))
        from .analysis import compare
        res.analysis = compare(original, rgb)
    return res


def reveal(stego: str | Path, password: str) -> Payload:
    rgb, _, _ = _load(stego)
    flat = rgb.reshape(-1)
    fail = StegoError("Nothing found. Wrong password, or the image was re-saved, resized or "
                      "converted to JPEG after hiding.")
    if flat.size < SALT_SLOTS + 2 * HEADER_BITS * min(STEALTH.values()):
        raise fail
    order = _layout(rgb.shape)
    salt = _bytes(stc.extract(flat[order[:SALT_SLOTS]] & 1, SALT_BITS, SALT_W, b"salt"))
    key, seed = _derive(password, salt)

    for rid, region in enumerate(_regions(order, salt)):
        lsb = flat[_region_order(region, seed, rid)] & 1
        code = _code_key(seed, rid)
        for w in STEALTH.values():
            frame = _frame_bits(region.size, w)
            if frame < HEADER_BITS + TAG_LEN * 8:
                continue
            head = _bytes(stc.extract(lsb, HEADER_BITS, w, code))
            nonce, len_b = head[:NONCE_LEN], head[NONCE_LEN:]
            ct_len = struct.unpack(">I", len_b)[0]
            if ct_len < TAG_LEN or HEADER_BITS + ct_len * 8 > frame:
                continue
            ct = _bytes(stc.extract(lsb, HEADER_BITS + ct_len * 8, w, code))[NONCE_LEN + LEN_LEN:]
            try:
                plain = AESGCM(key).decrypt(nonce, ct, _aad(salt, len_b, w))
            except InvalidTag:
                continue
            try:
                return _unpack(plain)
            except StegoError:
                raise
            except Exception as e:  # noqa: BLE001
                raise StegoError(f"Decrypted, but the payload is corrupt: {e}") from e
    raise fail
