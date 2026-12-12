import numpy as np
import pytest
from PIL import Image

from PIL import ImageFilter

from stegocrypt.analysis import analyse, compare, rs_rates
from stegocrypt.cli import main as cli
from stegocrypt.core import (KIND_FILE, KIND_TEXT, STEALTH, Payload, StegoError, capacities, capacity, hide,
                             reveal)
from stegocrypt import stc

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


def test_cli_analyse_and_decoy(tmp_path, monkeypatch, capsys):
    c = natural_cover(tmp_path / "n.png")
    monkeypatch.setenv("PW1", PW); monkeypatch.setenv("PW2", "decoy pw")
    cli(["hide", str(c), "-t", "real", "--decoy-text", "fake", "-o", str(tmp_path / "o.png"),
         "--password-env", "PW1", "--decoy-password-env", "PW2"])
    cli(["reveal", str(tmp_path / "o.png"), "--password-env", "PW2"])
    cli(["analyse", str(tmp_path / "o.png")])
    out = capsys.readouterr().out
    assert "RS (classic" in out and "fake" in out and "RS estimate" in out


# ---------------------------------------------------------------- bug-hunt regressions (v3.2)

FIXTURES = __import__("pathlib").Path(__file__).parent / "fixtures"


def test_golden_image_still_reveals():
    """Committed image made by v4.1. Any change that breaks it breaks every user's existing images."""
    g = FIXTURES / "golden_v4.1.png"
    assert reveal(g, "golden-pass").as_text() == "golden v4.1: if this fails, old images are unreadable"
    assert reveal(g, "golden-decoy").as_text() == "golden decoy"


def test_keyed_perm_is_pinned():
    """The shuffle is part of the file format. These values must never change."""
    from stegocrypt import stc
    assert stc.keyed_perm(b"pin", 20).tolist() == [5, 14, 12, 16, 10, 13, 1, 0, 15, 18, 6, 17, 4, 9, 8, 3, 19, 11, 2, 7]
    big = stc.keyed_perm(b"x", 1_000_003)
    assert np.array_equal(np.sort(big), np.arange(1_000_003))


def test_exif_rotation_respected(tmp_path):
    from PIL import ImageOps
    rgb = np.random.default_rng(0).integers(0, 256, (300, 500, 3), dtype=np.uint8)
    im = Image.fromarray(rgb); ex = im.getexif(); ex[0x0112] = 6        # "rotate 90 CW" like a phone
    im.save(tmp_path / "phone.jpg", exif=ex.tobytes(), quality=95)
    shown = ImageOps.exif_transpose(Image.open(tmp_path / "phone.jpg")).size
    r = hide(tmp_path / "phone.jpg", Payload.text("x"), PW, tmp_path / "o.png")
    assert Image.open(r.out_path).size == shown


def test_16bit_greyscale_not_blown_out(tmp_path):
    g = np.random.default_rng(1).integers(0, 65536, (200, 200)).astype(np.uint16)
    Image.fromarray(g).save(tmp_path / "g16.png")
    r = hide(tmp_path / "g16.png", Payload.text("x"), PW, tmp_path / "o.png")
    out = np.array(Image.open(r.out_path))[..., 0].astype(int)
    assert abs(out.mean() - (g >> 8).mean()) < 2
    assert reveal(r.out_path, PW).as_text() == "x"


def test_zip_bomb_refused(cover, tmp_path, monkeypatch):
    import stegocrypt.core as core
    monkeypatch.setattr(core, "MAX_UNPACKED", 1024 * 1024)           # 1 MB limit for the test
    bomb = Payload(KIND_FILE, b"\0" * (4 * 1024 * 1024), "bomb.bin")  # compresses to ~4 KB
    r = hide(cover, bomb, PW, tmp_path / "o.png", stealth="normal")
    with pytest.raises(StegoError, match="zip bomb"):
        reveal(r.out_path, PW)


def test_cli_strips_terminal_escapes():
    from stegocrypt.cli import _terminal_safe
    evil = "ok\x1b]0;pwned\x07\x1b[2J\x9b31mfake\nline2\ttab"
    safe = _terminal_safe(evil)
    assert "\x1b" not in safe and "\x07" not in safe and "\x9b" not in safe
    assert "line2\ttab" in safe and "\n" in safe


@pytest.mark.parametrize("data", [b"", b"not an image", b"\x89PNG\r\n\x1a\n" + b"\0" * 50])
def test_analyse_bad_files_clean_error(tmp_path, data):
    p = tmp_path / "bad.png"; p.write_bytes(data)
    with pytest.raises(StegoError):
        analyse(p)


def test_gui_ignores_stale_capacity(tmp_path):
    os = __import__("os"); os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from stegocrypt import gui
    app = QApplication.instance() or QApplication([])
    tab = gui.HideTab(gui.QThreadPool(), lambda s: None)
    tab.cover.path = "/new.png"
    tab.got_caps("/old.png", {k: 1 for k in STEALTH})               # late result for the previous image
    assert tab.caps is None
    tab.got_caps("/new.png", {k: 5 for k in STEALTH})
    assert tab.caps["ghost"] == 5


def test_gui_rejects_folder_payload(tmp_path):
    os = __import__("os"); os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from stegocrypt import gui
    app = QApplication.instance() or QApplication([])
    msgs = []
    tab = gui.HideTab(gui.QThreadPool(), msgs.append)
    tab.rb_file.setChecked(True)
    tab.file.path = str(tmp_path)                                    # a directory
    assert tab.payload() is None and "folder" in msgs[-1]



# ---------------------------------------------------------------- v4: STC / HILL / +-1

def test_stc_roundtrip_random():
    rng = np.random.default_rng(0)
    for _ in range(100):
        nm, w = int(rng.integers(1, 80)), int(rng.integers(1, 20))
        x = rng.integers(0, 2, nm * w, dtype=np.uint8)
        m = rng.integers(0, 2, nm, dtype=np.uint8)
        y = stc.embed(x, rng.random(x.size) + 0.01, m, w, b"k")
        assert np.array_equal(stc.extract(y, nm, w, b"k"), m)


def test_stc_beats_plain_lsb():
    rng = np.random.default_rng(1)
    n, w = 100_000, 16
    x = rng.integers(0, 2, n, dtype=np.uint8); m = rng.integers(0, 2, n // w, dtype=np.uint8)
    changes = int((stc.embed(x, np.ones(n), m, w, b"k") != x).sum())
    assert m.size / changes > 5            # plain LSB manages 2 bits per change


def test_changes_avoid_flat_areas(tmp_path):
    rng = np.random.default_rng(5)
    img = np.full((256, 256, 3), 120, np.uint8)
    img[:, 128:] = rng.integers(0, 256, (256, 128, 3), dtype=np.uint8)
    Image.fromarray(img).save(tmp_path / "half.png")
    r = hide(tmp_path / "half.png", Payload.text("z" * 200), PW, tmp_path / "o.png", stealth="normal")
    out = np.array(Image.open(r.out_path))
    flat_changes = int((out[:, :120] != img[:, :120]).sum())     # keep clear of the 15px cost blur
    tex_changes = int((out[:, 128:] != img[:, 128:]).sum())
    assert tex_changes > 100 * max(1, flat_changes)


def test_only_plus_minus_one(cover, tmp_path):
    r = hide(cover, Payload.text("a" * 500), PW, tmp_path / "o.png", stealth="normal")
    d = np.array(Image.open(r.out_path)).astype(int) - np.array(Image.open(cover)).astype(int)
    assert set(np.unique(d).tolist()) <= {-1, 0, 1}
    assert (d == 1).sum() > 0 and (d == -1).sum() > 0          # both directions used (LSB matching)


def test_stealth_levels_order(tmp_path):
    c = natural_cover(tmp_path / "n.png")
    rates = {lvl: hide(c, Payload.text("x"), PW, tmp_path / "o.png", stealth=lvl).value_change_rate for lvl in STEALTH}
    assert rates["normal"] > rates["high"] > rates["max"] > rates["ghost"] > 0


def test_changes_land_in_texture(tmp_path):
    c = natural_cover(tmp_path / "n.png")
    r = hide(c, Payload.text("x"), PW, tmp_path / "o.png", analyse=True)
    assert r.textured_share > 0.8


def test_rs_blind_to_plus_minus_one(tmp_path):
    """v4 uses +-1, which classic RS can't see, even at the least stealthy level."""
    c = natural_cover(tmp_path / "n.png")
    r = hide(c, Payload.text("x"), PW, tmp_path / "o.png", stealth="normal", analyse=True)
    assert r.analysis["delta"] < 0.02


def test_save_to_missing_folder_clean_error(cover, tmp_path):
    with pytest.raises(StegoError, match="save"):
        hide(cover, Payload.text("x"), PW, tmp_path / "no" / "such" / "dir" / "o.png")



# ---------------------------------------------------------------- bug-hunt regressions (v4.1)

def test_box_filter_exact_next_to_flat_areas():
    rng = np.random.default_rng(0)
    img = np.full((600, 800), 120.0); img[:, 400:] += rng.normal(0, 20, (600, 400))
    rho = np.minimum(1 / (stc._box(np.abs(stc._conv3(img, stc._KB)), 3) + 1e-10), stc.COST_CAP)
    fast = stc._box(rho, 15)
    pad = np.pad(rho, 7, mode="reflect")
    for y, x in [(50, 450), (300, 600), (550, 790), (10, 405)]:
        ref = pad[y:y + 15, x:x + 15].mean()
        assert abs(fast[y, x] - ref) / ref < 1e-6
    assert fast.min() > 0


def test_multi_chunk_roundtrip(cover, tmp_path, monkeypatch):
    monkeypatch.setattr(stc, "CHUNK_SLOTS", 4096)      # force many chunks on a small image
    f = tmp_path / "p.bin"; f.write_bytes(np.random.default_rng(4).bytes(3000))
    r = hide(cover, Payload.file(f), PW, tmp_path / "o.png", stealth="normal",
             decoy=Payload.text("d"), decoy_password="other pw")
    assert reveal(r.out_path, PW).data == f.read_bytes()
    assert reveal(r.out_path, "other pw").as_text() == "d"


def test_trellis_releases_gil():
    import threading, time
    rng = np.random.default_rng(0); n = 1_500_000
    x = rng.integers(0, 2, n, dtype=np.uint8); m = rng.integers(0, 2, n // 16, dtype=np.uint8)
    stc.embed(x[:1600], np.ones(1600), m[:100], 16, b"k")          # warm the JIT
    ticks, done = [], threading.Event()
    def ui():
        while not done.is_set():
            ticks.append(time.time()); time.sleep(0.005)
    th = threading.Thread(target=ui); th.start()
    t0 = time.time(); stc.embed(x, np.ones(n), m, 16, b"k"); done.set(); th.join()
    stalls = np.diff([t for t in ticks if t >= t0])
    assert stalls.size and stalls.max() < 0.2


def test_icc_profile_kept(tmp_path):
    from PIL import ImageCms
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    rgb = np.random.default_rng(0).integers(0, 256, (200, 300, 3), dtype=np.uint8)
    Image.fromarray(rgb).save(tmp_path / "p3.jpg", icc_profile=icc, quality=95)
    r = hide(tmp_path / "p3.jpg", Payload.text("x"), PW, tmp_path / "o.png")
    assert Image.open(r.out_path).info.get("icc_profile") == icc
    assert reveal(r.out_path, PW).as_text() == "x"


def test_huge_image_refused_cleanly(tmp_path, monkeypatch):
    import stegocrypt.core as core
    monkeypatch.setattr(core, "MAX_PIXELS", 10_000)
    Image.fromarray(np.zeros((200, 200, 3), np.uint8)).save(tmp_path / "big.png")
    with pytest.raises(StegoError, match="MP"):
        capacity(tmp_path / "big.png")


def test_no_numba_disk_cache_when_frozen(monkeypatch):
    import importlib, sys as _sys
    monkeypatch.setattr(_sys, "frozen", True, raising=False)
    import stegocrypt.stc as mod
    assert importlib.reload(mod)._CACHE is False
    monkeypatch.delattr(_sys, "frozen")
    importlib.reload(mod)
