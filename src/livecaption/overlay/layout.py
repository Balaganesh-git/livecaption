"""Toolkit-independent caption line wrapping."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, List, Sequence

Measure = Callable[[str], float]


@dataclass(frozen=True)
class Run:
    text: str
    tentative: bool = False


Line = List[Run]

_TOKEN = re.compile(r"\s*\S+|\s+$")


def wrap(runs: Sequence[Run], max_width: float, measure: Measure) -> List[Line]:
    """Greedy word wrap of styled text runs into lines no wider than ``max_width``.

    Words keep their leading whitespace except at the start of a line. A single
    word wider than a line (e.g. unsegmented CJK text) is split by characters.
    """
    lines: List[Line] = [[]]
    width = 0.0

    def append(text: str, tentative: bool) -> None:
        nonlocal width
        line = lines[-1]
        if line and line[-1].tentative == tentative:
            line[-1] = Run(line[-1].text + text, tentative)
        else:
            line.append(Run(text, tentative))
        width += measure(text)

    def new_line() -> None:
        nonlocal width
        lines.append([])
        width = 0.0

    for run in runs:
        for token in _TOKEN.findall(run.text):
            piece = token if lines[-1] else token.lstrip()
            if not piece:
                continue
            w = measure(piece)
            if lines[-1] and width + w > max_width:
                new_line()
                piece = token.lstrip()
                w = measure(piece)
            if w <= max_width:
                append(piece, run.tentative)
                continue
            for ch in piece:  # hard-break an over-long word
                if lines[-1] and width + measure(ch) > max_width:
                    new_line()
                    if ch.isspace():
                        continue
                append(ch, run.tentative)
    return [line for line in lines if line]


def last_lines(runs: Sequence[Run], max_width: float, measure: Measure, max_lines: int) -> List[Line]:
    """The bottom ``max_lines`` wrapped lines (captions roll upwards like YouTube's)."""
    return wrap(runs, max_width, measure)[-max_lines:]
