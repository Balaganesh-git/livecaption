"""YouTube-style caption window: frameless, translucent, always on top, click-through."""

from __future__ import annotations

import sys

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QGuiApplication, QPainter
from PySide6.QtWidgets import QWidget

from livecaption.config import OverlayConfig
from livecaption.overlay.layout import Run, last_lines

_COMMITTED = QColor(255, 255, 255)
_TENTATIVE = QColor(200, 200, 200)


class CaptionOverlay(QWidget):
    # Thread-safe entry point: emit from any thread, painting happens on the GUI thread.
    caption_changed = Signal(str, str)

    def __init__(self, config: OverlayConfig):
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
            | Qt.WindowType.NoDropShadowWindowHint,
        )
        self.config = config
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setWindowTitle("livecaption")

        self._font = QFont(config.font_family)
        self._font.setPointSizeF(config.font_size)
        self._font.setWeight(QFont.Weight.DemiBold)
        self._metrics = QFontMetricsF(self._font)
        self._pad_x = round(self._metrics.height() * 0.4)
        self._pad_y = round(self._metrics.height() * 0.08)
        self._line_height = self._metrics.height() + 2 * self._pad_y
        self._lines = []
        self._text = ("", "")

        self.caption_changed.connect(self.set_caption)
        self._place()
        if sys.platform == "win32":
            # Some players put their own window on top when going full screen.
            self._topmost_timer = QTimer(self)
            self._topmost_timer.timeout.connect(self._raise_topmost)
            self._topmost_timer.start(2000)

    @property
    def text(self) -> tuple:
        return self._text

    def _place(self) -> None:
        screens = QGuiApplication.screens()
        index = self.config.screen
        screen = screens[index] if index is not None and 0 <= index < len(screens) else QGuiApplication.primaryScreen()
        geo = screen.geometry()
        width = int(geo.width() * min(max(self.config.max_width, 0.2), 1.0))
        height = int(self._line_height * self.config.max_lines)
        x = geo.x() + (geo.width() - width) // 2
        if self.config.position == "top":
            y = geo.y() + self.config.margin
        else:
            y = geo.y() + geo.height() - self.config.margin - height
        self.setGeometry(x, y, width, height)
        self._text_width = width - 2 * self._pad_x

    @Slot(str, str)
    def set_caption(self, committed: str, tentative: str) -> None:
        self._text = (committed, tentative)
        runs = [Run(committed.lstrip(), False), Run(tentative if committed else tentative.lstrip(), True)]
        runs = [r for r in runs if r.text]
        self._lines = last_lines(runs, self._text_width, self._metrics.horizontalAdvance, self.config.max_lines)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if not self._lines:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        painter.setFont(self._font)
        background = QColor(8, 8, 8, int(255 * min(max(self.config.bg_opacity, 0.0), 1.0)))
        first_row = self.config.max_lines - len(self._lines) if self.config.position != "top" else 0
        for i, line in enumerate(self._lines):
            text_width = sum(self._metrics.horizontalAdvance(run.text) for run in line)
            box = QRectF(
                (self.width() - text_width) / 2 - self._pad_x,
                (first_row + i) * self._line_height,
                text_width + 2 * self._pad_x,
                self._line_height,
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(background)
            painter.drawRoundedRect(box, 3, 3)
            x = box.left() + self._pad_x
            baseline = box.top() + self._pad_y + self._metrics.ascent()
            for run in line:
                painter.setPen(_TENTATIVE if run.tentative else _COMMITTED)
                painter.drawText(QPointF(x, baseline), run.text)
                x += self._metrics.horizontalAdvance(run.text)
        painter.end()

    def _raise_topmost(self) -> None:
        import ctypes

        HWND_TOPMOST = -1
        flags = 0x0001 | 0x0002 | 0x0010  # SWP_NOSIZE | SWP_NOMOVE | SWP_NOACTIVATE
        ctypes.windll.user32.SetWindowPos(int(self.winId()), HWND_TOPMOST, 0, 0, 0, 0, flags)
