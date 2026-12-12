"""Command-line interface: stegocrypt hide | reveal | capacity."""
from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path

from .core import KIND_FILE, VERSION, Payload, StegoError, capacity, hide, reveal


def _password(args, confirm: bool) -> str:
    if args.password_env:
        pw = os.environ.get(args.password_env, "")
        if not pw:
            sys.exit(f"error: ${args.password_env} is empty or not set")
        return pw
    pw = getpass.getpass("Password: ")
    if confirm and getpass.getpass("Confirm:  ") != pw:
        sys.exit("error: passwords don't match")
    return pw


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
    h.add_argument("--password-env", metavar="VAR", help="read password from this env var")

    r = sub.add_parser("reveal", help="extract hidden data")
    r.add_argument("image")
    r.add_argument("-o", "--out-dir", default=".", help="where to write a hidden file (default: .)")
    r.add_argument("--password-env", metavar="VAR")

    c = sub.add_parser("capacity", help="how much an image can hold")
    c.add_argument("image")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "capacity":
            print(f"{capacity(args.image):,} bytes (after compression)")
        elif args.cmd == "hide":
            payload = Payload.text(args.text) if args.text is not None else Payload.file(args.file)
            res = hide(args.cover, payload, _password(args, confirm=True), args.out)
            pct = res.payload_bytes / max(1, res.capacity_bytes) * 100
            print(f"[+] hidden in {res.out_path}  ({res.payload_bytes:,} bytes, {pct:.1f}% of capacity, "
                  f"{res.pixels_changed:,} LSBs flipped)")
        elif args.cmd == "reveal":
            p = reveal(args.image, _password(args, confirm=False))
            if p.kind == KIND_FILE:
                out = Path(args.out_dir) / Path(p.name or "hidden.bin").name   # no path traversal
                if out.exists():
                    sys.exit(f"error: {out} already exists, not overwriting")
                out.write_bytes(p.data)
                print(f"[+] extracted file: {out} ({len(p.data):,} bytes)")
            else:
                print(p.as_text())
    except StegoError as e:
        sys.exit(f"error: {e}")
    except FileNotFoundError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
