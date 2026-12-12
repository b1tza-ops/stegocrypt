"""Command-line interface: stegocrypt hide | reveal | capacity | analyse."""
from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path

from .analysis import VERDICT_TEXT, analyse
from .core import (DEFAULT_STEALTH, KIND_FILE, STEALTH, VERSION, Payload, StegoError, capacities, hide,
                   reveal)


def _password(env: str | None, prompt: str, confirm: bool) -> str:
    if env:
        pw = os.environ.get(env, "")
        if not pw:
            sys.exit(f"error: ${env} is empty or not set")
        return pw
    pw = getpass.getpass(f"{prompt}: ")
    if confirm and getpass.getpass("Confirm: ") != pw:
        sys.exit("error: passwords don't match")
    return pw


_SAFE = {ord("\n"), ord("\t")}


def _terminal_safe(s: str) -> str:
    """Hidden text is attacker-controlled. Strip control characters (ANSI escapes etc.)
    so printing it can't rewrite the terminal, fake output or set the window title."""
    return "".join(ch if (ord(ch) >= 32 and ord(ch) != 127 and not 0x80 <= ord(ch) < 0xA0) or ord(ch) in _SAFE
                   else f"\\x{ord(ch):02x}" for ch in s)


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="stegocrypt", description="Hide encrypted data inside images.")
    ap.add_argument("--version", action="version", version=f"StegoCrypt {VERSION}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    h = sub.add_parser("hide", help="hide a message or file in an image")
    h.add_argument("cover", help="cover image (PNG, JPG, BMP, WebP...)")
    g = h.add_mutually_exclusive_group(required=True)
    g.add_argument("-t", "--text", help="message to hide")
    g.add_argument("-f", "--file", help="file to hide")
    h.add_argument("-o", "--out", required=True, help="output PNG")
    h.add_argument("-s", "--stealth", choices=list(STEALTH), default=DEFAULT_STEALTH,
                   help=f"fewer changes = less capacity (default: {DEFAULT_STEALTH})")
    d = h.add_mutually_exclusive_group()
    d.add_argument("--decoy-text", help="decoy message revealed by a second password")
    d.add_argument("--decoy-file", help="decoy file revealed by a second password")
    h.add_argument("--password-env", metavar="VAR", help="read password from this env var")
    h.add_argument("--decoy-password-env", metavar="VAR")
    h.add_argument("--no-analyse", action="store_true", help="skip the RS steganalysis check")

    r = sub.add_parser("reveal", help="extract hidden data")
    r.add_argument("image")
    r.add_argument("-o", "--out-dir", default=".", help="where to write a hidden file (default: .)")
    r.add_argument("--password-env", metavar="VAR")

    c = sub.add_parser("capacity", help="how much an image can hold at each stealth level")
    c.add_argument("image")

    a = sub.add_parser("analyse", aliases=["analyze"], help="RS steganalysis: estimate LSB embedding in an image")
    a.add_argument("image")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "capacity":
            for lvl, cap in capacities(args.image).items():
                print(f"{lvl:<7} {cap:>10,} bytes per message")
        elif args.cmd in ("analyse", "analyze"):
            res = analyse(args.image)
            print("RS estimate of LSB-embedded pixels: " + "  ".join(f"{k} {_pct(v)}" for k, v in res["rates"].items()))
            print(VERDICT_TEXT[res["verdict"]])
        elif args.cmd == "hide":
            payload = Payload.text(args.text) if args.text is not None else Payload.file(args.file)
            decoy = (Payload.text(args.decoy_text) if args.decoy_text is not None
                     else Payload.file(args.decoy_file) if args.decoy_file else None)
            pw = _password(args.password_env, "Password", confirm=True)
            dpw = _password(args.decoy_password_env, "Decoy password", confirm=True) if decoy else None
            res = hide(args.cover, payload, pw, args.out, stealth=args.stealth, decoy=decoy,
                       decoy_password=dpw, analyse=not args.no_analyse)
            print(f"[+] hidden in {res.out_path}")
            print(f"    stealth {res.stealth}: {res.payload_bytes:,} of {res.capacity_bytes:,} bytes"
                  + (f", decoy {res.decoy_bytes:,} bytes" if res.decoy_bytes is not None else ""))
            print(f"    {_pct(res.value_change_rate)} of pixel values changed by +-1"
                  + (f", {_pct(res.textured_share)} of them in textured areas" if res.analysis else ""))
            if res.analysis:
                an = res.analysis
                print(f"    RS (classic LSB-flip detector): {_pct(max(an['before'].values()))} -> "
                      f"{_pct(max(an['after'].values()))}  ({an['verdict']})")
        elif args.cmd == "reveal":
            p = reveal(args.image, _password(args.password_env, "Password", confirm=False))
            if p.kind == KIND_FILE:
                out = Path(args.out_dir) / Path(p.name or "hidden.bin").name
                if out.exists():
                    sys.exit(f"error: {out} already exists, not overwriting")
                out.write_bytes(p.data)
                print(f"[+] extracted file: {out} ({len(p.data):,} bytes)")
            else:
                print(_terminal_safe(p.as_text()) if sys.stdout.isatty() else p.as_text())
    except (StegoError, FileNotFoundError) as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
