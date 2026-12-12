# StegoCrypt v3

Hide encrypted messages and files inside images.

- **AES-256-GCM** authenticated encryption, so a tampered image fails loudly instead of decrypting garbage
- **Argon2id** key derivation (3 passes, 64 MiB), so password guessing is slow and memory-hard
- **DCT-energy pixel selection**: data only goes into the most textured half of the image, never into flat areas where LSB changes are easiest to detect
- **No magic header**: without the password, nothing marks the image as carrying data
- **Drag-and-drop GUI** (PySide6) plus a scriptable **CLI**

## Install

```bash
pip install ".[gui]"          # GUI + CLI
pip install .                 # CLI only
```

## Use

GUI:
```bash
stegocrypt-gui                # or: python -m stegocrypt
```

CLI:
```bash
stegocrypt capacity photo.jpg
stegocrypt hide photo.jpg -t "meet at 0300" -o out.png
stegocrypt hide photo.jpg -f secret.zip -o out.png
stegocrypt reveal out.png                 # prints text, or writes the hidden file to ./
```
Passwords are prompted (never passed on the command line). For scripts: `--password-env VAR`.

## How it works

1. The payload (text or file + filename) is packed and zlib-compressed.
2. A random 16-byte salt and your password go through Argon2id → 64 bytes: a 256-bit AES key and a 256-bit shuffle seed.
3. The payload is encrypted with AES-256-GCM (random 96-bit nonce; the salt and length are authenticated as AAD).
4. The image is split into 8×8 blocks and each block is ranked by the **AC energy of its DCT**, computed exactly with integer maths via Parseval's theorem (`Σx² − (Σx)²/64`), so the ranking is identical on every machine. Ranking uses the image with LSBs cleared, so embedding can't change which blocks are picked.
5. The salt goes into the LSBs of the highest-energy block. Everything else (nonce, length, ciphertext) is scattered across the top-half blocks in an order shuffled by the password-derived seed.
6. The output is always **PNG**. Lossy formats would destroy the hidden bits.

## Limits (read these)

- **Share the PNG as a file.** Anything that resizes or recompresses the image (WhatsApp, Instagram, Discord previews, "optimisers", screenshots) destroys the data.
- **Your password is the security.** Anyone holding the image can try passwords offline. Argon2id slows that down a lot, but a weak password still falls. Use a long passphrase.
- **Steganography hides; it doesn't make you invisible.** LSB embedding can still be spotted by statistical steganalysis, especially at high fill levels. Energy-based selection and low fill (under ~10% of capacity) help. Assume a determined analyst with the original cover can tell something changed.
- Capacity is roughly `(W × H) / 2 × 3 / 8` bytes for a busy photo: about 380 KB for 1080p.

## Develop

```bash
pip install ".[gui,dev]"
pytest -q
```

Build a Windows .exe:
```bash
pip install pyinstaller
pyinstaller --onefile --windowed --name StegoCrypt -p . stegocrypt/__main__.py
```

## Licence

MIT © b1tza
