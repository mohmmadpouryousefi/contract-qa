"""Split a contract's raw text into clause chunks with character offsets.

A rule on the text alone: CUAD clause snippets, "<omitted>" parts and category labels are never used, so the clause
table carries no gold. Every chunk is a contiguous span of the raw text; its display text is that span with
whitespace collapsed (the scorer normalizes whitespace, so a quote copied from it still locates).

1. Paragraphs are the text between blank lines.
2. A paragraph longer than MAX_CHARS is cut at sentence ends (". ", "; ", ": ") or line breaks, as late as fits;
   a single sentence longer than MAX_CHARS is cut at a space. Texts without blank lines go through this step whole.
3. A piece shorter than MIN_CHARS (a heading, a short line) joins the next piece, or the previous one at the end,
   if the result fits.
"""

import bisect
import re
from dataclasses import dataclass

MAX_CHARS = 1200  # raw span length; well under the scorer's MAX_CITATION_CHARS (2000), so quoting a whole
#                   chunk is never too long by itself
MIN_CHARS = 200

PARAGRAPH_BREAK_RE = re.compile(r"\n[ \t\r\f\v]*\n")
SENTENCE_BREAK_RE = re.compile(r"(?<=[.;:])\s+|\n")


@dataclass(frozen=True)
class Chunk:
    ord: int
    start: int  # raw character offsets: raw[start:end]
    end: int
    text: str   # raw[start:end] with whitespace collapsed


def strip_span(raw: str, s: int, e: int) -> tuple[int, int]:
    while s < e and raw[s].isspace():
        s += 1
    while e > s and raw[e - 1].isspace():
        e -= 1
    return s, e


def paragraphs(raw: str) -> list[tuple[int, int]]:
    spans, s = [], 0
    for m in PARAGRAPH_BREAK_RE.finditer(raw):
        spans.append(strip_span(raw, s, m.start()))
        s = m.end()
    spans.append(strip_span(raw, s, len(raw)))
    return [(s, e) for s, e in spans if e > s]


def split_long(raw: str, s: int, e: int, max_chars: int = MAX_CHARS) -> list[tuple[int, int]]:
    """Cut [s, e) into pieces of at most max_chars, preferring the latest sentence or line break that fits."""
    breaks = [m.end() for m in SENTENCE_BREAK_RE.finditer(raw, s, e)]
    pieces, cur = [], s
    while e - cur > max_chars:
        i = bisect.bisect_right(breaks, cur + max_chars) - 1
        cut = breaks[i] if i >= 0 and breaks[i] > cur else None
        if cut is None:  # one long sentence: cut at the last space that fits, or hard if there is none
            space = raw.rfind(" ", cur + 1, cur + max_chars)
            cut = space if space > cur else cur + max_chars
        piece = strip_span(raw, cur, cut)
        if piece[1] > piece[0]:
            pieces.append(piece)
        cur = strip_span(raw, cut, e)[0]
    if e > cur:
        pieces.append((cur, e))
    return pieces


def merge_short(pieces: list[tuple[int, int]], min_chars: int = MIN_CHARS,
                max_chars: int = MAX_CHARS) -> list[tuple[int, int]]:
    """A short piece joins the piece after it (a heading belongs to its section); a short piece at the end, or one
    whose next piece doesn't fit, joins the piece before it if that fits."""
    out: list[tuple[int, int]] = []

    def join_back(piece: tuple[int, int]) -> None:
        if out and piece[1] - out[-1][0] <= max_chars:
            out[-1] = (out[-1][0], piece[1])
        else:
            out.append(piece)

    pending = None  # a short piece waiting for the next one
    for s, e in pieces:
        if pending is not None:
            if e - pending[0] <= max_chars:
                s = pending[0]
            else:
                join_back(pending)
            pending = None
        if e - s < min_chars:
            pending = (s, e)
        else:
            out.append((s, e))
    if pending is not None:
        join_back(pending)
    return out


def chunk_text(raw: str) -> list[Chunk]:
    pieces = [p for s, e in paragraphs(raw) for p in split_long(raw, s, e)]
    return [Chunk(i, s, e, " ".join(raw[s:e].split())) for i, (s, e) in enumerate(merge_short(pieces))]
