import numpy as np
import pytest
from PIL import Image

from stegocrypt.cli import main as cli
from stegocrypt.core import (KIND_FILE, KIND_TEXT, Payload, StegoError, _ranked_slots, capacity, hide,
                             reveal)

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
    r = hide(cover, Payload.file(secret), PW, tmp_path / "out.png")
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
    with pytest.raises(StegoError, match="only fits"):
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
