import numpy as np
import pytest
from PIL import Image

from PIL import ImageFilter

from stegocrypt.analysis import analyse, compare, rs_rates
from stegocrypt.cli import main as cli
from stegocrypt.core import (KIND_FILE, KIND_TEXT, STEALTH, Payload, StegoError, _ranked_slots, capacities,
                             capacity, hide, reveal)

PW = "correct horse battery staple"


def make_cover(path, w=480, h=320, mode="RGB", seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    base = np.dstack([x / w * 255, y / h * 255, (x * y) % 255]).astype(np.float32)
    base += rng.normal(0, 18, base.shape)
    rgb = np.clip(base, 0, 255).astype(np.uint8)
    if mode == "RGBA":
        a = np.full((h, w, 1), 255, np.uint8); a[:40] = 128
        Image.fromarray(np.dstack([rgb, a]), "RGBA").save(path)
    else:
        Image.fromarray(rgb).save(path)
    return path


@pytest.fixture
def cover(tmp_path):
    return make_cover(tmp_path / "cover.png")


def test_text_roundtrip(cover, tmp_path):
    msg = "meet at 0300 — bring the 🔑"
    r = hide(cover, Payload.text(msg), PW, tmp_path / "out.png")
    p = reveal(r.out_path, PW)
    assert p.kind == KIND_TEXT and p.as_text() == msg


def test_file_roundtrip(cover, tmp_path):
    secret = tmp_path / "loot.bin"
    secret.write_bytes(np.random.default_rng(3).bytes(5000))
    r = hide(cover, Payload.file(secret), PW, tmp_path / "out.png", stealth="normal")
    p = reveal(r.out_path, PW)
    assert p.kind == KIND_FILE and p.name == "loot.bin" and p.data == secret.read_bytes()


def test_wrong_password(cover, tmp_path):
    r = hide(cover, Payload.text("x"), PW, tmp_path / "out.png")
    with pytest.raises(StegoError):
        reveal(r.out_path, PW + "!")


def test_clean_image_has_nothing(cover):
    with pytest.raises(StegoError):
        reveal(cover, PW)


def test_too_big(cover, tmp_path):
    big = np.random.default_rng(1).bytes(capacity(cover) + 100)   # random = incompressible
    f = tmp_path / "big.bin"; f.write_bytes(big)
    with pytest.raises(StegoError, match="fits"):
        hide(cover, Payload.file(f), PW, tmp_path / "out.png")


def test_fills_to_capacity(cover, tmp_path):
    cap = capacity(cover)
    f = tmp_path / "max.bin"
    f.write_bytes(np.random.default_rng(2).bytes(cap - 40))        # zlib adds a little overhead
    r = hide(cover, Payload.file(f), PW, tmp_path / "out.png")
    assert reveal(r.out_path, PW).data == f.read_bytes()


def test_selection_stable_after_embedding(cover, tmp_path):
    r = hide(cover, Payload.text("a" * 3000), PW, tmp_path / "out.png")
    a = np.array(Image.open(cover).convert("RGB"))
    b = np.array(Image.open(r.out_path).convert("RGB"))
    assert np.array_equal(_ranked_slots(a), _ranked_slots(b))
    assert np.abs(a.astype(int) - b.astype(int)).max() == 1            # only LSBs change


def test_only_textured_blocks_touched(tmp_path):
    rng = np.random.default_rng(5)
    img = np.full((256, 256, 3), 120, np.uint8)                        # flat left half
    img[:, 128:] = rng.integers(0, 256, (256, 128, 3), dtype=np.uint8) # noisy right half
    Image.fromarray(img).save(tmp_path / "half.png")
    r = hide(tmp_path / "half.png", Payload.text("z" * 2000), PW, tmp_path / "out.png")
    out = np.array(Image.open(r.out_path))
    assert np.array_equal(out[:, :128], img[:, :128])                  # flat side untouched


def test_flat_image_rejected(tmp_path):
    Image.new("RGB", (200, 200), (30, 30, 30)).save(tmp_path / "flat.png")
    with pytest.raises(StegoError, match="no texture"):
        hide(tmp_path / "flat.png", Payload.text("hi"), PW, tmp_path / "out.png")


def test_rgba_alpha_preserved(tmp_path):
    c = make_cover(tmp_path / "rgba.png", mode="RGBA")
    r = hide(c, Payload.text("alpha ok"), PW, tmp_path / "out.png")
    out = Image.open(r.out_path)
    assert out.mode == "RGBA"
    assert np.array_equal(np.array(out)[..., 3], np.array(Image.open(c))[..., 3])
    assert reveal(r.out_path, PW).as_text() == "alpha ok"


def test_jpeg_cover_outputs_png(tmp_path):
    c = make_cover(tmp_path / "c.png")
    Image.open(c).save(tmp_path / "c.jpg", quality=90)
    r = hide(tmp_path / "c.jpg", Payload.text("from jpeg"), PW, tmp_path / "out.jpg")
    assert r.out_path.suffix == ".png"
    assert reveal(r.out_path, PW).as_text() == "from jpeg"


def test_jpeg_recompression_destroys(cover, tmp_path):
    r = hide(cover, Payload.text("fragile"), PW, tmp_path / "out.png")
    Image.open(r.out_path).save(tmp_path / "shared.jpg", quality=95)
    with pytest.raises(StegoError):
        reveal(tmp_path / "shared.jpg", PW)


def test_fresh_salt_each_time(cover, tmp_path):
    a = hide(cover, Payload.text("same"), PW, tmp_path / "a.png").out_path
    b = hide(cover, Payload.text("same"), PW, tmp_path / "b.png").out_path
    assert not np.array_equal(np.array(Image.open(a)), np.array(Image.open(b)))


def test_no_plaintext_leaks(cover, tmp_path):
    r = hide(cover, Payload.text("SUPERSECRETMARKER" * 20), PW, tmp_path / "out.png")
    lsb = (np.array(Image.open(r.out_path)).reshape(-1) & 1).astype(np.uint8)
    for shift in range(8):
        assert b"SUPERSECRET" not in np.packbits(lsb[shift:]).tobytes()


def test_cli_roundtrip(cover, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SC_PW", PW)
    cli(["hide", str(cover), "-t", "via cli", "-o", str(tmp_path / "o.png"), "--password-env", "SC_PW"])
    cli(["reveal", str(tmp_path / "o.png"), "--password-env", "SC_PW"])
    assert "via cli" in capsys.readouterr().out


def test_cli_file_no_traversal(cover, tmp_path, monkeypatch):
    monkeypatch.setenv("SC_PW", PW)
    evil = Payload(KIND_FILE, b"pwned", "../../evil.txt")
    hide(cover, evil, PW, tmp_path / "o.png")
    outdir = tmp_path / "x"; outdir.mkdir()
    cli(["reveal", str(tmp_path / "o.png"), "-o", str(outdir), "--password-env", "SC_PW"])
    assert (outdir / "evil.txt").read_bytes() == b"pwned"
    assert not (tmp_path / "evil.txt").exists()


# ---------------------------------------------------------------- v3.1 features

def natural_cover(path, w=640, h=480, seed=0):
    """Camera-like synthetic photo: smooth structure, textured patches, mild noise, slight blur."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w] / max(w, h)
    img = np.full((h, w, 3), 128.0)
    for c in range(3):
        for _ in range(6):
            fx, fy, ph = rng.uniform(1, 12), rng.uniform(1, 12), rng.uniform(0, 6.28)
            img[..., c] += rng.uniform(10, 40) * np.sin(2 * np.pi * (fx * x + fy * y) + ph)
    tex = np.kron(rng.normal(0, 1, (h // 2 + 1, w // 2 + 1, 3)), np.ones((2, 2, 1)))[:h, :w] * 18
    img += tex * (np.sin(6 * x) * np.cos(5 * y) > 0)[..., None] + rng.normal(0, 2, (h, w, 3))
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6)).save(path)
    return path


@pytest.mark.parametrize("level", list(STEALTH))
def test_every_stealth_level_roundtrips(cover, tmp_path, level):
    r = hide(cover, Payload.text(f"level {level}"), PW, tmp_path / "o.png", stealth=level)
    assert reveal(r.out_path, PW).as_text() == f"level {level}"


def test_capacity_shrinks_with_stealth(cover):
    caps = capacities(cover)
    assert caps["normal"] > caps["high"] > caps["max"] > caps["ghost"] > 0


@pytest.mark.parametrize("level,k", list(STEALTH.items()))
def test_matrix_embedding_change_rate(cover, tmp_path, level, k):
    r = hide(cover, Payload.text("hi"), PW, tmp_path / "o.png", stealth=level)
    expected = 1 / 2 ** k                      # n/(n+1) changes per n slots
    assert abs(r.change_rate - expected) < 0.01


def test_padding_hides_payload_size(cover, tmp_path):
    cap = capacity(cover, "max")
    small = hide(cover, Payload.text("x"), PW, tmp_path / "s.png", stealth="max")
    f = tmp_path / "big.bin"; f.write_bytes(np.random.default_rng(9).bytes(cap - 40))
    big = hide(cover, Payload.file(f), PW, tmp_path / "b.png", stealth="max")
    assert small.slots_used == big.slots_used
    assert abs(small.change_rate - big.change_rate) < 0.003


def test_decoy_both_passwords(cover, tmp_path):
    r = hide(cover, Payload.text("the real plans"), PW, tmp_path / "o.png",
             decoy=Payload.text("shopping list"), decoy_password="decoy pass 123")
    assert reveal(r.out_path, PW).as_text() == "the real plans"
    assert reveal(r.out_path, "decoy pass 123").as_text() == "shopping list"
    with pytest.raises(StegoError):
        reveal(r.out_path, "neither of them")


def test_decoy_image_looks_like_single(cover, tmp_path):
    single = hide(cover, Payload.text("a"), PW, tmp_path / "a.png")
    double = hide(cover, Payload.text("a"), PW, tmp_path / "b.png", decoy=Payload.text("b"), decoy_password="other pw")
    assert single.slots_used == double.slots_used
    assert abs(single.change_rate - double.change_rate) < 0.003


def test_real_payload_region_is_random(cover, tmp_path, monkeypatch):
    import stegocrypt.core as core
    for rid in (0, 1):
        monkeypatch.setattr(core.secrets, "randbelow", lambda n, rid=rid: rid)
        r = hide(cover, Payload.text(f"in region {rid}"), PW, tmp_path / f"r{rid}.png",
                 decoy=Payload.text("decoy"), decoy_password="other pw")
        assert reveal(r.out_path, PW).as_text() == f"in region {rid}"
        assert reveal(r.out_path, "other pw").as_text() == "decoy"


def test_decoy_password_must_differ(cover, tmp_path):
    with pytest.raises(StegoError, match="different"):
        hide(cover, Payload.text("a"), PW, tmp_path / "o.png", decoy=Payload.text("b"), decoy_password=PW)


def test_rs_clean_vs_heavy(tmp_path):
    c = np.array(Image.open(natural_cover(tmp_path / "n.png")))
    assert max(rs_rates(c).values()) < 0.06            # RS has a few % of noise on clean images
    heavy = (c & 0xFE) | np.random.default_rng(0).integers(0, 2, c.shape, dtype=np.uint8)
    assert min(rs_rates(heavy).values()) > 0.5             # far above the "high" threshold


def test_rs_tracks_stealth(tmp_path):
    c = natural_cover(tmp_path / "n.png")
    deltas = {lvl: hide(c, Payload.text("x"), PW, tmp_path / f"{lvl}.png", stealth=lvl, analyse=True).analysis["delta"]
              for lvl in ("normal", "ghost")}
    assert deltas["ghost"] < 0.02 < deltas["normal"]


def test_cli_analyse_and_decoy(tmp_path, monkeypatch, capsys):
    c = natural_cover(tmp_path / "n.png")
    monkeypatch.setenv("PW1", PW); monkeypatch.setenv("PW2", "decoy pw")
    cli(["hide", str(c), "-t", "real", "--decoy-text", "fake", "-o", str(tmp_path / "o.png"),
         "--password-env", "PW1", "--decoy-password-env", "PW2"])
    cli(["reveal", str(tmp_path / "o.png"), "--password-env", "PW2"])
    cli(["analyse", str(tmp_path / "o.png")])
    out = capsys.readouterr().out
    assert "RS before" in out and "fake" in out and "RS estimate" in out
