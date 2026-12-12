"""StegoCrypt v3 core: encrypt a payload, then hide it in the textured parts of an image.

Pipeline
--------
hide:   payload -> pack -> zlib -> AES-256-GCM (key from Argon2id) -> LSBs of high-energy pixels
reveal: high-energy pixels -> salt -> Argon2id -> keyed slot order -> AES-256-GCM decrypt -> unzip -> unpack

Pixel selection
---------------
The cover is split into 8x8 blocks. Each block is ranked by the AC energy of its 8x8
orthonormal DCT (the total energy of every coefficient except DC). Busy, textured blocks
score high; flat sky or walls score low. Only the top half of blocks is ever written to,
because LSB changes in flat areas are what steganalysis spots first.

By Parseval's theorem, the AC energy of an orthonormal DCT equals
    sum(x^2) - (sum x)^2 / 64
over the block's pixels, so it's computed exactly in integer maths. That makes the ranking
bit-identical on every machine, which matters: one flipped tie and extraction fails.

Ranking is done on the image with every LSB cleared, so embedding (which only touches
LSBs) can't change which blocks get picked.

Layout
------
- First 128 slots (highest-energy block, fixed order): 16-byte Argon2id salt
- Remaining slots, in an order shuffled by a key derived from the password:
  nonce (12) | ciphertext length (4, big-endian) | ciphertext + GCM tag
There's no magic header, so without the password the image carries no obvious marker.
"""
from __future__ import annotations

import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from argon2.low_level import Type, hash_secret_raw
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from PIL import Image

VERSION = "3.0.0"
AAD_PREFIX = b"StegoCrypt-v3"
SALT_LEN, NONCE_LEN, LEN_LEN, TAG_LEN = 16, 12, 4, 16
SALT_BITS = SALT_LEN * 8
HEADER_BITS = (NONCE_LEN + LEN_LEN) * 8

# Argon2id: 3 passes, 64 MiB, 4 lanes. Takes ~0.3-1 s on a normal PC.
KDF_TIME, KDF_MEMORY_KIB, KDF_LANES = 3, 64 * 1024, 4

KIND_TEXT, KIND_FILE = 0, 1


class StegoError(Exception):
    """Something the user should see: bad image, too small, wrong password, etc."""


@dataclass
class Payload:
    kind: int            # KIND_TEXT or KIND_FILE
    data: bytes
    name: str = ""       # original filename for KIND_FILE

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
    payload_bytes: int     # bytes actually embedded (after compression + encryption)
    capacity_bytes: int    # max embeddable bytes for this cover
    pixels_changed: int    # LSBs that actually flipped


# ---------------------------------------------------------------- image helpers

def _load(path: str | Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (rgb uint8 HxWx3, alpha HxW or None). Metadata is dropped on purpose."""
    try:
        im = Image.open(path)
        im.load()
    except Exception as e:  # noqa: BLE001
        raise StegoError(f"Couldn't open image: {e}") from e
    alpha = None
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        arr = np.array(im)
        alpha = arr[..., 3].copy()
        rgb = arr[..., :3].copy()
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
    """Exact integer AC energy of the 8x8 DCT of each block (x64 scale), shape (bh, bw)."""
    h8, w8 = rgb.shape[0] // 8 * 8, rgb.shape[1] // 8 * 8
    if h8 == 0 or w8 == 0:
        raise StegoError("Image is too small (needs to be at least 8x8 pixels).")
    m = (rgb[:h8, :w8] & 0xFE).astype(np.int64)
    luma = (77 * m[..., 0] + 150 * m[..., 1] + 29 * m[..., 2]) >> 8      # integer BT.601
    blocks = luma.reshape(h8 // 8, 8, w8 // 8, 8)
    s1 = blocks.sum(axis=(1, 3))
    s2 = (blocks * blocks).sum(axis=(1, 3))
    return 64 * s2 - s1 * s1        # = 64 * (sum of squared AC DCT coefficients)


def _ranked_slots(rgb: np.ndarray) -> np.ndarray:
    """Flat indices into rgb.reshape(-1) for every usable LSB, best block first."""
    energy = _block_energy(rgb)
    bh, bw = energy.shape
    flat_e = energy.reshape(-1)
    idx = np.arange(flat_e.size)
    order = np.lexsort((idx, -flat_e))              # energy desc, then block index asc
    keep = order[: max(1, flat_e.size // 2)]        # top half of blocks only
    keep = keep[flat_e[keep] > 0]                   # never write into perfectly flat blocks
    if keep.size == 0:
        raise StegoError("Image has no texture to hide data in (it's a flat colour). Use a photo.")
    by, bx = np.divmod(keep, bw)
    dy, dx = np.divmod(np.arange(64), 8)
    W = rgb.shape[1]
    pix = (by[:, None] * 8 + dy[None, :]) * W + (bx[:, None] * 8 + dx[None, :])   # (nb, 64)
    return (pix[:, :, None] * 3 + np.arange(3)[None, None, :]).reshape(-1)


def _derive(password: str, salt: bytes) -> tuple[bytes, np.random.Generator]:
    if not password:
        raise StegoError("Password can't be empty.")
    k = hash_secret_raw(password.encode("utf-8"), salt, time_cost=KDF_TIME,
                        memory_cost=KDF_MEMORY_KIB, parallelism=KDF_LANES,
                        hash_len=64, type=Type.ID)
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(k[32:], "big")))
    return k[:32], rng


def _bits(b: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(b, dtype=np.uint8))


def _bytes(bits: np.ndarray) -> bytes:
    return np.packbits(bits.astype(np.uint8)).tobytes()


# ---------------------------------------------------------------- payload packing

def _pack(p: Payload) -> bytes:
    name = p.name.encode("utf-8")[:1024]
    raw = struct.pack(">BH", p.kind, len(name)) + name + p.data
    return zlib.compress(raw, 9)


def _unpack(blob: bytes) -> Payload:
    raw = zlib.decompress(blob)
    kind, nlen = struct.unpack(">BH", raw[:3])
    name = raw[3:3 + nlen].decode("utf-8", errors="replace")
    return Payload(kind, raw[3 + nlen:], name)


# ---------------------------------------------------------------- public API

def capacity(cover: str | Path) -> int:
    """Max bytes of compressed payload this cover can carry."""
    rgb, _ = _load(cover)
    return _capacity_from_slots(_ranked_slots(rgb).size)


def _capacity_from_slots(n_slots: int) -> int:
    free_bits = n_slots - SALT_BITS - HEADER_BITS
    return max(0, free_bits // 8 - TAG_LEN - 3)    # -3: pack header overhead


def packed_size(p: Payload) -> int:
    """Size the payload takes after compression (what counts against capacity)."""
    return len(_pack(p))


def hide(cover: str | Path, payload: Payload, password: str, out: str | Path) -> HideResult:
    rgb, alpha = _load(cover)
    slots = _ranked_slots(rgb)
    cap = _capacity_from_slots(slots.size)

    plain = _pack(payload)
    if len(plain) > cap:
        raise StegoError(f"Payload is {len(plain):,} bytes after compression, but this image "
                         f"only fits {cap:,}. Use a bigger or busier image.")

    salt = os.urandom(SALT_LEN)
    key, rng = _derive(password, salt)
    nonce = os.urandom(NONCE_LEN)
    ct_len = len(plain) + TAG_LEN
    len_b = struct.pack(">I", ct_len)
    ct = AESGCM(key).encrypt(nonce, plain, AAD_PREFIX + salt + len_b)

    rest = slots[SALT_BITS:]
    perm = rng.permutation(rest.size)
    stream = _bits(nonce + len_b + ct)
    targets = np.concatenate([slots[:SALT_BITS], rest[perm[: stream.size]]])
    bits = np.concatenate([_bits(salt), stream])

    flat = rgb.reshape(-1)
    before = flat[targets].copy()
    flat[targets] = (before & 0xFE) | bits
    changed = int(np.count_nonzero(before != flat[targets]))

    out = Path(out)
    if out.suffix.lower() != ".png":
        out = out.with_suffix(".png")       # lossy formats would destroy the LSBs
    _save(out, rgb, alpha)
    return HideResult(out, len(salt) + len(nonce) + 4 + len(ct), cap, changed)


def reveal(stego: str | Path, password: str) -> Payload:
    rgb, _ = _load(stego)
    slots = _ranked_slots(rgb)
    flat = rgb.reshape(-1)
    fail = StegoError("Nothing found. Wrong password, or the image was re-saved, resized or "
                      "converted to JPEG after hiding.")
    if slots.size < SALT_BITS + HEADER_BITS:
        raise fail

    salt = _bytes(flat[slots[:SALT_BITS]] & 1)
    key, rng = _derive(password, salt)
    rest = slots[SALT_BITS:]
    perm = rng.permutation(rest.size)

    head = _bytes(flat[rest[perm[:HEADER_BITS]]] & 1)
    nonce, len_b = head[:NONCE_LEN], head[NONCE_LEN:]
    ct_len = struct.unpack(">I", len_b)[0]
    if ct_len < TAG_LEN or HEADER_BITS + ct_len * 8 > rest.size:
        raise fail
    ct = _bytes(flat[rest[perm[HEADER_BITS: HEADER_BITS + ct_len * 8]]] & 1)
    try:
        plain = AESGCM(key).decrypt(nonce, ct, AAD_PREFIX + salt + len_b)
    except InvalidTag:
        raise fail from None
    try:
        return _unpack(plain)
    except Exception as e:  # noqa: BLE001
        raise StegoError(f"Decrypted, but the payload is corrupt: {e}") from e
