"""PySide6 drag-and-drop GUI for StegoCrypt."""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QFont, QGuiApplication, QIcon, QPixmap
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout,
                               QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
                               QProgressBar, QPushButton, QRadioButton, QSizePolicy, QStackedWidget, QTabWidget,
                               QVBoxLayout, QWidget)

from .analysis import VERDICT_TEXT, analyse
from .core import DEFAULT_STEALTH, KIND_FILE, STEALTH, VERSION, Payload, StegoError, capacities, hide, packed_size, reveal

IMG_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff);;All files (*)"

QSS = """
* { font-family: 'Inter', 'Segoe UI', sans-serif; font-size: 14px; color: #e8ecf2; }
QMainWindow, QWidget#root { background: #0d1015; }
QTabWidget::pane { border: 0; }
QTabBar::tab { background: transparent; color: #9aa6b6; padding: 10px 22px; font-size: 15px; font-weight: 600;
               border-bottom: 2px solid transparent; }
QTabBar::tab:selected { color: #e8ecf2; border-bottom: 2px solid #ff3b30; }
QLabel#title { font-size: 22px; font-weight: 700; }
QLabel#muted, QLabel#hint { color: #9aa6b6; }
QLabel#hint { font-size: 12px; }
QFrame#card { background: #141922; border: 1px solid #263040; border-radius: 12px; }
QLabel#drop { background: #10141b; border: 2px dashed #34404f; border-radius: 12px; color: #9aa6b6; padding: 12px; }
QLabel#drop[hover="true"] { border-color: #ff3b30; color: #e8ecf2; }
QLineEdit, QPlainTextEdit { background: #0d1015; border: 1px solid #263040; border-radius: 8px; padding: 8px;
                            selection-background-color: #ff3b30; }
QLineEdit:focus, QPlainTextEdit:focus { border-color: #8fd3ff; }
QPushButton { background: #1c2330; border: 1px solid #263040; border-radius: 8px; padding: 10px 18px; font-weight: 600; }
QPushButton:hover { border-color: #3b4a60; }
QPushButton#primary { background: #ff3b30; border-color: #ff3b30; color: white; }
QPushButton#primary:hover { background: #ff5148; }
QPushButton:disabled { background: #161b23; color: #5a6575; border-color: #1f2733; }
QRadioButton, QCheckBox { spacing: 8px; color: #c4cdd9; }
QComboBox { background: #0d1015; border: 1px solid #263040; border-radius: 8px; padding: 7px 10px; }
QComboBox QAbstractItemView { background: #141922; selection-background-color: #ff3b30; }
QProgressBar { background: #0d1015; border: 1px solid #263040; border-radius: 6px; height: 12px; text-align: center; }
QProgressBar::chunk { background: #8fd3ff; border-radius: 5px; }
QProgressBar[over="true"]::chunk { background: #ff3b30; }
"""


# ------------------------------------------------------------------ helpers

class _Sig(QObject):
    done = Signal(object)
    failed = Signal(str)


class Task(QRunnable):
    """Run fn in the thread pool; result/error comes back on the GUI thread via signals."""
    def __init__(self, fn, *args):
        super().__init__()
        self.fn, self.args, self.sig = fn, args, _Sig()

    def run(self):
        try:
            self.sig.done.emit(self.fn(*self.args))
        except StegoError as e:
            self.sig.failed.emit(str(e))
        except Exception as e:  # noqa: BLE001
            self.sig.failed.emit(f"Unexpected error: {e}")


def human(n: int) -> str:
    for unit in ("B", "KB", "MB"):
        if n < 1024:
            return f"{n:,.0f} {unit}" if unit == "B" else f"{n:,.1f} {unit}"
        n /= 1024
    return f"{n:,.1f} GB"


class DropZone(QLabel):
    """Click or drop a file. Shows an image thumbnail when given one."""
    picked = Signal(str)

    def __init__(self, prompt: str, images_only: bool = True):
        super().__init__(prompt)
        self.prompt, self.images_only = prompt, images_only
        self.setObjectName("drop")
        self.setAlignment(Qt.AlignCenter)
        self.setWordWrap(True)
        self.setAcceptDrops(True)
        self.setMinimumHeight(190)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCursor(Qt.PointingHandCursor)
        self.path: str | None = None

    def _hover(self, on: bool):
        self.setProperty("hover", on)
        self.style().unpolish(self); self.style().polish(self)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and e.mimeData().urls()[0].isLocalFile():
            e.acceptProposedAction(); self._hover(True)

    def dragLeaveEvent(self, e):
        self._hover(False)

    def dropEvent(self, e):
        self._hover(False)
        self.set_path(e.mimeData().urls()[0].toLocalFile())

    def mousePressEvent(self, e):
        f, _ = QFileDialog.getOpenFileName(self, "Choose file", "", IMG_FILTER if self.images_only else "All files (*)")
        if f:
            self.set_path(f)

    def set_path(self, path: str):
        self.path = path
        pm = QPixmap(path) if self.images_only else QPixmap()
        if not pm.isNull():
            self.setPixmap(pm.scaled(self.width() - 24, self.height() - 24, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            p = Path(path)
            self.setText(f"📄  {p.name}\n{human(p.stat().st_size) if p.is_file() else 'folder'}")
        self.setToolTip(path)
        self.picked.emit(path)

    def clear_path(self):
        self.path = None
        self.setPixmap(QPixmap()); self.setText(self.prompt)


def card(*widgets_or_layouts) -> QFrame:
    f = QFrame(); f.setObjectName("card")
    v = QVBoxLayout(f); v.setContentsMargins(18, 16, 18, 18); v.setSpacing(10)
    for w in widgets_or_layouts:
        v.addLayout(w) if isinstance(w, (QVBoxLayout, QHBoxLayout, QGridLayout)) else v.addWidget(w)
    return f


def label(text: str, obj: str = "") -> QLabel:
    l = QLabel(text); l.setWordWrap(True)
    if obj: l.setObjectName(obj)
    return l


def password_field(placeholder: str) -> QLineEdit:
    e = QLineEdit(); e.setEchoMode(QLineEdit.Password); e.setPlaceholderText(placeholder)
    return e


# ------------------------------------------------------------------ Hide tab

STEALTH_LABELS = {
    "ghost": "Ghost: 1/32 bit per value (stealthiest)",
    "max": "Max: 1/16 bit per value (recommended)",
    "high": "High: 1/8 bit per value",
    "normal": "Normal: 1/4 bit per value (most capacity)",
}


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


class HideTab(QWidget):
    def __init__(self, pool: QThreadPool, status):
        super().__init__()
        self.pool, self.status = pool, status
        self.caps: dict[str, int] | None = None
        self.need = self.need_decoy = 0

        self.cover = DropZone("Drop a cover image here\nor click to browse\n\nBusy photos hide data best")
        self.cover.picked.connect(self.on_cover)
        self.cover_info = label("No image yet.", "muted")

        self.rb_text, self.rb_file = QRadioButton("Message"), QRadioButton("File")
        self.rb_text.setChecked(True)
        grp = QButtonGroup(self); grp.addButton(self.rb_text); grp.addButton(self.rb_file)
        self.rb_text.toggled.connect(self.on_mode)
        mode = QHBoxLayout(); mode.addWidget(self.rb_text); mode.addWidget(self.rb_file); mode.addStretch()

        self.text = QPlainTextEdit(); self.text.setPlaceholderText("Type the secret message…")
        self.file = DropZone("Drop any file to hide\nor click to browse", images_only=False)
        self.file.setMinimumHeight(120)
        self.stack = QStackedWidget(); self.stack.addWidget(self.text); self.stack.addWidget(self.file)

        self.stealth = QComboBox()
        for key in ("ghost", "max", "high", "normal"):
            self.stealth.addItem(STEALTH_LABELS[key], key)
        self.stealth.setCurrentIndex(self.stealth.findData(DEFAULT_STEALTH))
        self.stealth.currentIndexChanged.connect(self.update_meter)
        srow = QHBoxLayout(); srow.addWidget(label("Stealth", "muted")); srow.addWidget(self.stealth, 1)

        self.debounce = QTimer(self, singleShot=True, interval=250, timeout=self.update_meter)
        self.text.textChanged.connect(self.debounce.start)
        self.file.picked.connect(lambda _: self.update_meter())

        self.meter = QProgressBar(); self.meter.setTextVisible(False); self.meter.setRange(0, 1000)
        self.meter_lbl = label("Capacity: choose a cover image", "hint")

        # passwords + decoy
        self.pw, self.pw2 = password_field("Password"), password_field("Confirm password")
        self.show_pw = QCheckBox("Show")
        pwrow = QHBoxLayout(); pwrow.addWidget(self.pw); pwrow.addWidget(self.pw2); pwrow.addWidget(self.show_pw)
        self.pw_hint = label("", "hint")

        self.use_decoy = QCheckBox("Add a decoy message, revealed by a different password")
        self.decoy_box = QWidget()
        dv = QVBoxLayout(self.decoy_box); dv.setContentsMargins(0, 0, 0, 0); dv.setSpacing(8)
        self.decoy_text = QPlainTextEdit(); self.decoy_text.setPlaceholderText("Something harmless to hand over under pressure…")
        self.decoy_text.setMaximumHeight(70)
        self.dpw, self.dpw2 = password_field("Decoy password"), password_field("Confirm decoy password")
        drow = QHBoxLayout(); drow.addWidget(self.dpw); drow.addWidget(self.dpw2)
        dv.addWidget(self.decoy_text); dv.addLayout(drow)
        self.decoy_box.setVisible(False)
        self.use_decoy.toggled.connect(lambda on: (self.decoy_box.setVisible(on), self.update_meter()))
        self.decoy_text.textChanged.connect(self.debounce.start)

        self.show_pw.toggled.connect(lambda on: [w.setEchoMode(QLineEdit.Normal if on else QLineEdit.Password)
                                                 for w in (self.pw, self.pw2, self.dpw, self.dpw2)])
        for w in (self.pw, self.pw2, self.dpw, self.dpw2):
            w.textChanged.connect(self.validate)

        self.go = QPushButton("Hide && save as PNG…"); self.go.setObjectName("primary"); self.go.setEnabled(False)
        self.go.clicked.connect(self.run)

        left = QVBoxLayout(); left.addWidget(card(label("1 · Cover image", "title"), self.cover, self.cover_info), 1)
        right = QVBoxLayout()
        right.addWidget(card(label("2 · What to hide", "title"), mode, self.stack, srow, self.meter, self.meter_lbl), 1)
        right.addWidget(card(label("3 · Password", "title"), pwrow, self.pw_hint, self.use_decoy, self.decoy_box, self.go))
        h = QHBoxLayout(self); h.setContentsMargins(0, 12, 0, 0); h.setSpacing(16)
        h.addLayout(left, 5); h.addLayout(right, 6)
        self.validate()

    def level(self) -> str:
        return self.stealth.currentData()

    MAX_FILE = 64 * 1024 * 1024        # bigger than any image could hold; don't read it into memory

    def payload(self) -> Payload | None:
        if self.rb_text.isChecked():
            t = self.text.toPlainText()
            return Payload.text(t) if t else None
        if not self.file.path:
            return None
        p = Path(self.file.path)
        if not p.is_file():
            self.file.clear_path(); self.status("That's a folder. Zip it first, then hide the zip.")
            return None
        if p.stat().st_size > self.MAX_FILE:
            self.file.clear_path(); self.status(f"{p.name} is over {self.MAX_FILE // 2**20} MB, far more than any image can hold.")
            return None
        try:
            return Payload.file(p)
        except OSError as e:
            self.file.clear_path(); self.status(f"Couldn't read {p.name}: {e}")
            return None

    def decoy(self) -> Payload | None:
        if not self.use_decoy.isChecked():
            return None
        t = self.decoy_text.toPlainText()
        return Payload.text(t) if t else None

    def on_mode(self):
        self.stack.setCurrentIndex(0 if self.rb_text.isChecked() else 1)
        self.update_meter()

    def on_cover(self, path: str):
        self.caps = None
        self.cover_info.setText("Measuring capacity…")
        t = Task(capacities, path)
        t.sig.done.connect(lambda caps, path=path: self.got_caps(path, caps))
        t.sig.failed.connect(lambda m, path=path: path == self.cover.path and (self.cover_info.setText(m), self.validate()))
        self.pool.start(t)

    def got_caps(self, path: str, caps: dict):
        if path != self.cover.path:       # a newer image was picked while this one was measuring
            return
        self.caps = caps
        self.cover_info.setText(f"{Path(self.cover.path).name}  ·  per message: "
                                + "  ".join(f"{k} {human(caps[k])}" for k in ("ghost", "max", "high", "normal")))
        self.update_meter()

    def update_meter(self):
        p, d = self.payload(), self.decoy()
        self.need = packed_size(p) if p else 0
        self.need_decoy = packed_size(d) if d else 0
        biggest = max(self.need, self.need_decoy)
        if self.caps is None:
            self.meter.setValue(0)
            self.meter_lbl.setText(f"Payload: {human(self.need)} after compression. Choose a cover image." if self.need
                                   else "Capacity: choose a cover image")
        else:
            cap = self.caps[self.level()]
            frac = biggest / max(1, cap)
            self.meter.setValue(min(1000, int(frac * 1000)))
            self.meter.setProperty("over", frac > 1)
            self.meter.style().unpolish(self.meter); self.meter.style().polish(self.meter)
            txt = f"{human(self.need)} of {human(cap)}"
            if self.use_decoy.isChecked():
                txt += f"  ·  decoy {human(self.need_decoy)}"
            txt += ". The image always looks equally full, whatever you hide."
            if frac > 1:
                txt = "Too big for this image at this stealth level. Pick a lower level or a bigger photo."
            self.meter_lbl.setText(txt)
        self.validate()

    def validate(self):
        pw, pw2 = self.pw.text(), self.pw2.text()
        ok = bool(pw) and pw == pw2
        hint = "Use a long passphrase. The key is derived with Argon2id."
        if pw2 and pw != pw2:
            hint, ok = "Passwords don't match.", False
        elif pw and len(pw) < 10:
            hint = "Short password. Anyone with the image can brute-force it offline, so go longer."
        if self.use_decoy.isChecked():
            dpw, dpw2 = self.dpw.text(), self.dpw2.text()
            if not self.need_decoy:
                ok = False
            elif not dpw or dpw != dpw2:
                ok = False
                if dpw2 and dpw != dpw2:
                    hint = "Decoy passwords don't match."
            elif dpw == pw:
                ok, hint = False, "The decoy password must be different from the real one."
        self.pw_hint.setText(hint)
        cap = self.caps[self.level()] if self.caps else None
        fits = cap is not None and 0 < self.need <= cap and self.need_decoy <= cap
        self.go.setEnabled(bool(self.cover.path and ok and fits))

    def run(self):
        src = Path(self.cover.path)
        out, _ = QFileDialog.getSaveFileName(self, "Save stego image", str(src.with_name(src.stem + "_sc.png")), "PNG (*.png)")
        if not out:
            return
        self.go.setEnabled(False); self.status("Encrypting, hiding and running steganalysis…")
        # read every widget here on the GUI thread; the worker only gets plain values
        cover, payload, pw, level = self.cover.path, self.payload(), self.pw.text(), self.level()
        decoy = self.decoy()
        dpw = self.dpw.text() if decoy else None
        t = Task(lambda: hide(cover, payload, pw, out, stealth=level, decoy=decoy,
                              decoy_password=dpw, analyse=True))
        t.sig.done.connect(self.done)
        t.sig.failed.connect(self.failed)
        self.pool.start(t)

    def done(self, r):
        an = r.analysis
        self.status(f"Saved {r.out_path.name}. {pct(r.value_change_rate)} of pixel values changed, "
                    f"{pct(r.textured_share)} of them in textured areas.")
        for w in (self.pw, self.pw2, self.dpw, self.dpw2):
            w.clear()
        before, after = max(an["before"].values()), max(an["after"].values())
        QMessageBox.information(self, "Done",
            f"Hidden in:\n{r.out_path}\n\n"
            f"Stealth: {r.stealth}\n"
            f"{pct(r.value_change_rate)} of pixel values changed by ±1, {pct(r.textured_share)} of them in textured areas\n"
            + (f"Decoy: {human(r.decoy_bytes)} in the other region\n" if r.decoy_bytes is not None else "")
            + f"\nClassic RS detector: {pct(before)} before → {pct(after)} after ({an['verdict']})\n\n"
            "Share the PNG as a file. Re-saving, resizing or sending it through apps that compress images destroys the data.")

    def failed(self, msg: str):
        self.status("Failed."); self.validate()
        QMessageBox.warning(self, "Couldn't hide", msg)


# ------------------------------------------------------------------ Reveal tab

class RevealTab(QWidget):
    def __init__(self, pool: QThreadPool, status):
        super().__init__()
        self.pool, self.status, self.result = pool, status, None

        self.img = DropZone("Drop a StegoCrypt PNG here\nor click to browse")
        self.img.picked.connect(lambda _: self.validate())
        self.pw = password_field("Password")
        self.pw.textChanged.connect(self.validate); self.pw.returnPressed.connect(self.run)
        self.go = QPushButton("Reveal"); self.go.setObjectName("primary"); self.go.setEnabled(False)
        self.go.clicked.connect(self.run)
        self.an = QPushButton("Analyse"); self.an.setEnabled(False); self.an.setToolTip("RS steganalysis: does this image look like it hides LSB data?")
        self.an.clicked.connect(self.analyse)
        row = QHBoxLayout(); row.addWidget(self.pw, 1); row.addWidget(self.go); row.addWidget(self.an)

        self.out = QPlainTextEdit(); self.out.setReadOnly(True); self.out.setPlaceholderText("Hidden content appears here.")
        self.copy = QPushButton("Copy text"); self.save = QPushButton("Save file…")
        self.copy.clicked.connect(lambda: (QGuiApplication.clipboard().setText(self.out.toPlainText()), self.status("Copied.")))
        self.save.clicked.connect(self.save_file)
        for b in (self.copy, self.save): b.setEnabled(False)
        btns = QHBoxLayout(); btns.addWidget(self.copy); btns.addWidget(self.save); btns.addStretch()

        left = QVBoxLayout(); left.addWidget(card(label("1 · Stego image", "title"), self.img, row), 1)
        right = QVBoxLayout(); right.addWidget(card(label("2 · Result", "title"), self.out, btns), 1)
        h = QHBoxLayout(self); h.setContentsMargins(0, 12, 0, 0); h.setSpacing(16)
        h.addLayout(left, 5); h.addLayout(right, 6)

    def validate(self):
        self.go.setEnabled(bool(self.img.path and self.pw.text()))
        self.an.setEnabled(bool(self.img.path))

    def analyse(self):
        self.an.setEnabled(False); self.status("Running RS steganalysis…")
        t = Task(analyse, self.img.path)
        t.sig.done.connect(self.analysed)
        t.sig.failed.connect(lambda m: (self.validate(), self.status("Analysis failed."),
                                        QMessageBox.warning(self, "Couldn't analyse", m)))
        self.pool.start(t)

    def analysed(self, res: dict):
        self.validate(); self.copy.setEnabled(False); self.save.setEnabled(False)
        rates = "   ".join(f"{k} {pct(v)}" for k, v in res["rates"].items())
        self.out.setPlainText(f"RS steganalysis of {Path(self.img.path).name}\n\n"
                              f"Estimated LSB-embedded pixels:\n{rates}\n\n{VERDICT_TEXT[res['verdict']]}\n\n"
                              "Clean photos usually read 0–5%. This test can't see encrypted data, only the "
                              "statistical fingerprint LSB changes leave behind.")
        self.status("Analysis done.")

    def run(self):
        if not self.go.isEnabled():
            return
        self.go.setEnabled(False); self.status("Deriving key and searching…")
        t = Task(reveal, self.img.path, self.pw.text())
        t.sig.done.connect(self.done); t.sig.failed.connect(self.failed)
        self.pool.start(t)

    def done(self, p: Payload):
        self.result = p; self.pw.clear(); self.validate()
        if p.kind == KIND_FILE:
            self.out.setPlainText(f"Hidden file: {p.name or 'hidden.bin'}\nSize: {human(len(p.data))}\n\nClick “Save file…” to write it to disk.")
            self.copy.setEnabled(False); self.save.setEnabled(True)
        else:
            self.out.setPlainText(p.as_text())
            self.copy.setEnabled(True); self.save.setEnabled(False)
        self.status("Revealed.")

    def failed(self, msg: str):
        self.status("Nothing found."); self.validate()
        self.out.clear(); self.copy.setEnabled(False); self.save.setEnabled(False)
        QMessageBox.warning(self, "Couldn't reveal", msg)

    def save_file(self):
        if not self.result:
            return
        name = Path(self.result.name or "hidden.bin").name
        f, _ = QFileDialog.getSaveFileName(self, "Save hidden file", name)
        if f:
            Path(f).write_bytes(self.result.data)
            self.status(f"Saved {Path(f).name}.")


# ------------------------------------------------------------------ window

class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"StegoCrypt {VERSION}")
        self.resize(1100, 780)
        self.pool = QThreadPool.globalInstance()

        root = QWidget(); root.setObjectName("root")
        v = QVBoxLayout(root); v.setContentsMargins(24, 18, 24, 12)
        head = QHBoxLayout()
        logo = QLabel("◆"); logo.setStyleSheet("color:#ff3b30;font-size:20px;")
        name = QLabel("StegoCrypt"); name.setStyleSheet("font-size:24px;font-weight:700;")
        sub = label("AES-256-GCM  ·  Argon2id  ·  syndrome-trellis codes  ·  HILL costs  ·  ±1 embedding", "muted"); sub.setWordWrap(False)
        head.addWidget(logo); head.addWidget(name); head.addSpacing(10); head.addWidget(sub); head.addStretch()
        v.addLayout(head)

        self.status_lbl = label("Ready.", "hint")
        tabs = QTabWidget()
        tabs.addTab(HideTab(self.pool, self.set_status), "Hide")
        tabs.addTab(RevealTab(self.pool, self.set_status), "Reveal")
        v.addWidget(tabs, 1)
        v.addWidget(self.status_lbl)
        self.setCentralWidget(root)

    def set_status(self, s: str):
        self.status_lbl.setText(s)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("StegoCrypt")
    app.setStyleSheet(QSS)
    w = Main(); w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
