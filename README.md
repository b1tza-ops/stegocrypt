# StegoCrypt v3.2

Hide encrypted messages and files inside images, and check how detectable the result is.

- **AES-256-GCM** authenticated encryption, with the key derived by **Argon2id** (3 passes, 64 MiB)
- **DCT-energy pixel selection**: only the busiest half of the image is ever touched
- **Matrix embedding** (Hamming codes): the same data with far fewer changed pixels
- **Constant footprint**: the image always looks equally full, whether it holds 10 bytes or the maximum
- **Plausible deniability**: an optional decoy message with its own password, which is indistinguishable from an image without one
- **Built-in steganalysis**: RS analysis on every output, plus an "Analyse" button for any image
- **No magic header**: without a password, nothing marks the image as carrying data
- Drag-and-drop **GUI** (PySide6) and a scriptable **CLI**

## Install

```bash
pip install ".[gui]"          # GUI + CLI
pip install .                 # CLI only
```

## Use

```bash
stegocrypt-gui                # or: python -m stegocrypt
```

```bash
stegocrypt capacity photo.jpg
stegocrypt hide photo.jpg -t "meet at 0300" -o out.png                  # default stealth: ghost
stegocrypt hide photo.jpg -f secret.zip -o out.png -s normal            # more room, less stealth
stegocrypt hide photo.jpg -t "real plans" --decoy-text "shopping list" -o out.png
stegocrypt reveal out.png                 # whichever password you type decides what comes out
stegocrypt analyse suspicious.png         # RS steganalysis on any image
```
Passwords are prompted, never passed as arguments. For scripts: `--password-env VAR` and `--decoy-password-env VAR`.

## Stealth levels

| Level | Code | Bits changed | Capacity (1080p photo, per message) | RS result* |
|---|---|---|---|---|
| ghost (default) | Hamming(63,6) | ~1.6% | ~18 KB | low |
| max | Hamming(31,5) | ~3.1% | ~31 KB | low–moderate |
| high | Hamming(15,4) | ~6.3% | ~52 KB | moderate |
| normal | Hamming(7,3) | ~12.5% | ~83 KB | high |

\*Measured increase in RS-estimated embedding rate on test images. Your photos will vary; the app measures every output.

## How it works

1. The payload (text, or a file plus its filename) is packed and zlib-compressed.
2. A random 16-byte salt and your password go through Argon2id, giving 64 bytes: a 256-bit AES key and a 256-bit shuffle seed.
3. The payload is encrypted with AES-256-GCM. The salt, length and stealth level are authenticated as AAD.
4. The image is split into 8×8 blocks, ranked by the **AC energy of each block's DCT**. Thanks to Parseval's theorem this is computed exactly in integers (`Σx² − (Σx)²/64`), so the ranking is identical on every machine. Ranking ignores LSBs, so embedding can't change it. Only the top half of blocks is used.
5. The salt goes into the highest-energy block. Every other usable slot is split into **two equal regions**.
6. The real message goes into a **randomly chosen** region; the decoy, or pure random padding, fills the other. Each region is read in an order shuffled by its own password, and is **always completely filled**: `nonce | length | ciphertext | random padding`.
7. Bits are written with **matrix embedding**: k message bits per group of 2^k − 1 pixels, changing at most one pixel per group.
8. Reveal derives the key once, then tries both regions at every stealth level. Only the right password and region passes the GCM check.

## Deniability: what it does and doesn't do

Every image has two full regions of random-looking data, whether or not a decoy exists. If you're forced to give up a password, give the decoy's. Nothing in the image proves a second message exists. The tool can't protect you from someone who doesn't believe you, or who has your original cover photo to compare against, so never keep the original next to the stego image.

## Limits (read these)

- **Share the PNG as a file.** Anything that resizes or recompresses it (WhatsApp, Instagram, Discord previews, screenshots) destroys the data.
- **Your password is the security.** Anyone with the image can guess passwords offline. Argon2id slows that down a lot; a weak password still falls.
- **RS "low" doesn't mean undetectable.** RS is a classic detector. Modern machine-learning steganalysis is stronger, especially with access to many of your images. Ghost level plus a busy, high-resolution photo is your best bet.
- **Fixed footprint costs capacity.** Each message gets half the space, and padding always fills the rest. That's the price of not leaking size or decoy existence.
- v3.2 changed the image format (portable shuffle). Images from v3.0/v3.1 need the version that made them. From v3.2 on, a committed golden image in the tests guards the format.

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
