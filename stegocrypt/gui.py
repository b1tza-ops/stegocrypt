"""PySide6 drag-and-drop GUI for StegoCrypt."""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QFont, QGuiApplication, QIcon, QPixmap
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QFileDialog, QFrame, QGridLayout,
                               QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
                               QProgressBar, QPushButton, QRadioButton, QSizePolicy, QStackedWidget, QTabWidget,
                               QVBoxLayout, QWidget)

from .core import KIND_FILE, VERSION, Payload, StegoError, capacity, hide, packed_size, reveal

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
            self.setText(f"📄  {Path(path).name}\n{human(Path(path).stat().st_size)}")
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

class HideTab(QWidget):
    def __init__(self, pool: QThreadPool, status):
        super().__init__()
        self.pool, self.status = pool, status
        self.cap: int | None = None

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
        self.file.setMinimumHeight(140)
        self.stack = QStackedWidget(); self.stack.addWidget(self.text); self.stack.addWidget(self.file)

        self.debounce = QTimer(self, singleShot=True, interval=250, timeout=self.update_meter)
        self.text.textChanged.connect(self.debounce.start)
        self.file.picked.connect(lambda _: self.update_meter())

        self.meter = QProgressBar(); self.meter.setTextVisible(False); self.meter.setRange(0, 1000)
        self.meter_lbl = label("Capacity: choose a cover image", "hint")

        self.pw, self.pw2 = password_field("Password"), password_field("Confirm password")
        self.show_pw = QCheckBox("Show")
        self.show_pw.toggled.connect(lambda on: [w.setEchoMode(QLineEdit.Normal if on else QLineEdit.Password) for w in (self.pw, self.pw2)])
        self.pw_hint = label("Use a long passphrase — the key is derived with Argon2id.", "hint")
        for w in (self.pw, self.pw2): w.textChanged.connect(self.validate)
        pwrow = QHBoxLayout(); pwrow.addWidget(self.pw); pwrow.addWidget(self.pw2); pwrow.addWidget(self.show_pw)

        self.go = QPushButton("Hide && save as PNG…"); self.go.setObjectName("primary"); self.go.setEnabled(False)
        self.go.clicked.connect(self.run)

        left = QVBoxLayout(); left.addWidget(card(label("1 · Cover image", "title"), self.cover, self.cover_info), 1)
        right = QVBoxLayout()
        right.addWidget(card(label("2 · What to hide", "title"), mode, self.stack, self.meter, self.meter_lbl), 1)
        right.addWidget(card(label("3 · Password", "title"), pwrow, self.pw_hint, self.go))
        h = QHBoxLayout(self); h.setContentsMargins(0, 12, 0, 0); h.setSpacing(16)
        h.addLayout(left, 5); h.addLayout(right, 6)

    def payload(self) -> Payload | None:
        if self.rb_text.isChecked():
            t = self.text.toPlainText()
            return Payload.text(t) if t else None
        return Payload.file(self.file.path) if self.file.path else None

    def on_mode(self):
        self.stack.setCurrentIndex(0 if self.rb_text.isChecked() else 1)
        self.update_meter()

    def on_cover(self, path: str):
        self.cap = None
        self.cover_info.setText("Measuring capacity…")
        t = Task(capacity, path)
        t.sig.done.connect(self.got_cap)
        t.sig.failed.connect(lambda m: (self.cover_info.setText(m), self.validate()))
        self.pool.start(t)

    def got_cap(self, cap: int):
        self.cap = cap
        p = Path(self.cover.path)
        self.cover_info.setText(f"{p.name}  ·  holds up to {human(cap)} (compressed)")
        self.update_meter()

    def update_meter(self):
        p = self.payload()
        need = packed_size(p) if p else 0
        self.need = need
        if self.cap is None:
            self.meter.setValue(0)
            self.meter_lbl.setText(f"Payload: {human(need)} after compression — choose a cover image" if need else "Capacity: choose a cover image")
        else:
            frac = need / max(1, self.cap)
            self.meter.setValue(min(1000, int(frac * 1000)))
            self.meter.setProperty("over", frac > 1)
            self.meter.style().unpolish(self.meter); self.meter.style().polish(self.meter)
            self.meter_lbl.setText(f"{human(need)} of {human(self.cap)} used ({frac*100:.1f}%)" + ("  — too big for this image" if frac > 1 else ""))
        self.validate()

    def validate(self):
        need = getattr(self, "need", 0)
        ok_pw = bool(self.pw.text()) and self.pw.text() == self.pw2.text()
        if self.pw2.text() and self.pw.text() != self.pw2.text():
            self.pw_hint.setText("Passwords don't match.")
        elif self.pw.text() and len(self.pw.text()) < 10:
            self.pw_hint.setText("Short password. Anyone with the image can brute-force it offline — go longer.")
        else:
            self.pw_hint.setText("Use a long passphrase — the key is derived with Argon2id.")
        fits = self.cap is not None and 0 < need <= self.cap
        self.go.setEnabled(bool(self.cover.path and ok_pw and fits))

    def run(self):
        src = Path(self.cover.path)
        out, _ = QFileDialog.getSaveFileName(self, "Save stego image", str(src.with_name(src.stem + "_sc.png")), "PNG (*.png)")
        if not out:
            return
        self.go.setEnabled(False); self.status("Encrypting and hiding…")
        t = Task(hide, self.cover.path, self.payload(), self.pw.text(), out)
        t.sig.done.connect(self.done)
        t.sig.failed.connect(self.failed)
        self.pool.start(t)

    def done(self, r):
        self.status(f"Saved {r.out_path.name} — {human(r.payload_bytes)} hidden, {r.pixels_changed:,} LSBs changed.")
        self.pw.clear(); self.pw2.clear()
        QMessageBox.information(self, "Done", f"Hidden in:\n{r.out_path}\n\nShare the PNG as a file. "
                                "Re-saving, resizing or sending it through apps that compress images will destroy the data.")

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
        row = QHBoxLayout(); row.addWidget(self.pw, 1); row.addWidget(self.go)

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
        self.resize(1040, 680)
        self.pool = QThreadPool.globalInstance()

        root = QWidget(); root.setObjectName("root")
        v = QVBoxLayout(root); v.setContentsMargins(24, 18, 24, 12)
        head = QHBoxLayout()
        logo = QLabel("◆"); logo.setStyleSheet("color:#ff3b30;font-size:20px;")
        name = QLabel("StegoCrypt"); name.setStyleSheet("font-size:24px;font-weight:700;")
        sub = label("AES-256-GCM  ·  Argon2id  ·  DCT-energy pixel selection", "muted"); sub.setWordWrap(False)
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
