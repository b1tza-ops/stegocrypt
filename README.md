# StegoCrypt v4.1

Content-adaptive steganography: hide encrypted messages and files inside images, changing as few
pixels as possible, in the places they're least likely to be noticed.

- **Syndrome-trellis codes (STC)**, the coding method behind modern adaptive steganography (HUGO, WOW, HILL). They give 5–7 message bits per changed pixel, vs 2 for plain LSB.
- **HILL cost function**: every pixel value gets a "how suspicious would a change be here" cost, and the trellis coder finds the cheapest set of changes. About 90% of changes land in noisy texture; smooth areas are left almost untouched.
- **±1 embedding** (LSB matching) instead of bit flipping, which defeats the RS, SPA and chi-square family of detectors
- **AES-256-GCM** encryption with **Argon2id** key derivation
- **Constant footprint**: every image carries a full frame, so payload size doesn't show
- **Plausible deniability**: an optional decoy message with its own password, indistinguishable from an image without one
- **No magic header**, **drag-and-drop GUI** (PySide6) and a **CLI**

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
stegocrypt hide photo.jpg -t "meet at 0300" -o out.png                  # default stealth: max
stegocrypt hide photo.jpg -f secret.zip -o out.png -s normal            # more room, less stealth
stegocrypt hide photo.jpg -t "real plans" --decoy-text "shopping list" -o out.png
stegocrypt reveal out.png                 # whichever password you type decides what comes out
stegocrypt analyse suspicious.png         # RS check for classic LSB-flip embedding
```
Passwords are prompted, never passed as arguments. For scripts: `--password-env VAR` and `--decoy-password-env VAR`.

## Stealth levels

Stealth = relative payload: how many message bits each pixel value carries.

| Level | Bits per value | Capacity per message (1080p) | Pixel values changed* |
|---|---|---|---|
| normal | 1/4 | ~95 KB | ~4% |
| high | 1/8 | ~47 KB | ~1.7% |
| **max** (default) | 1/16 | ~24 KB | ~1% |
| ghost | 1/32 | ~12 KB | ~0.4% |

\*Measured on test images; each change is ±1 on one colour value. Changes cluster in texture. The app reports both numbers for every image you make.

## How it works

1. The payload (text, or a file plus its filename) is packed and zlib-compressed.
2. A random 16-byte salt and your password go through Argon2id, giving a 256-bit AES key and a 256-bit secret seed.
3. The payload is encrypted with AES-256-GCM. The salt, length and stealth level are authenticated.
4. Every R, G and B value in the image is a slot. Each gets a **HILL cost**: a KB high-pass filter, then 3×3 averaging of the absolute residual, inverted, then a 15×15 spread. Noisy texture is cheap; smooth sky and walls are very expensive.
5. Slots are put in a public order (a keyed Feistel permutation built from SHAKE-256 and fixed integer maths, so it's identical on every machine). The salt is STC-embedded first, then the rest is split into **two regions** by a salt-keyed shuffle.
6. The real message goes into a **random** region and the decoy, or pure random padding, into the other. Each region is read in its password's secret order, with its own secret code, and is always completely filled: `nonce | length | ciphertext | random padding`.
7. The **trellis coder** (Viterbi over 128 states) finds the LSB pattern that encodes the frame at the lowest total cost. Each needed change is applied as **+1 or −1** at random.
8. Reveal only needs the LSBs, never the costs. It reads the salt, derives the key, and tries both regions at every stealth level until the GCM tag checks out.

The receiver never needs the cost map, so the cost function can be improved in future versions without breaking existing images.

## Deniability: what it does and doesn't do

Every image has two full regions of random-looking data, whether or not a decoy exists. If you're forced to give up a password, give the decoy's. Nothing in the image proves a second message exists. The tool can't protect you from someone who doesn't believe you, or who has your original cover photo to compare against, so never keep the original next to the stego image.

## Limits (read these)

- **Share the PNG as a file.** Anything that resizes or recompresses it (WhatsApp, Instagram, Discord previews, screenshots) destroys the data.
- **Your password is the security.** Anyone with the image can guess passwords offline. Argon2id slows that a lot; a weak password still falls.
- **Detectability is about payload size.** At 1/16 bit per value, STC + HILL is in the range that research-grade ML detectors (SRM + ensemble classifiers) struggle with, but "struggle" isn't "can't". Less payload, a bigger image and a noisier photo all help. Cartoons, screenshots and heavily compressed JPEGs are poor covers.
- **The RS check is now a sanity check, not a verdict.** RS detects bit flipping; v4 doesn't flip bits, so RS will read low at every level. The numbers that matter are the change rate and how much of it landed in texture.
- **Fixed footprint costs capacity.** Each message gets half the image, and padding always fills the rest.
- **Format history:** v4.1 isn't readable by v4.0 or v3.x. A committed golden image in the tests guards the format from here on.
- First run compiles the trellis coder with Numba (a few seconds); after that it's cached.
- **Big photos:** a 12 MP photo needs about 1 GB of RAM and takes roughly 5–15 s depending on CPU cores. The limit is 100 MP.
- Colour profiles (e.g. iPhone Display P3) are kept. EXIF metadata (location, camera) is deliberately removed.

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
