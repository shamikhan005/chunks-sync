"""Bounded character chunking with optional edit-resilient boundaries."""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal, get_args

ChunkStrategy = Literal["fixed", "markdown", "content_defined"]
STRATEGIES = get_args(ChunkStrategy)


@dataclass
class Chunk:
    index: int
    text: str
    char_start: int
    char_end: int


def validate_chunking(chunk_size: int, overlap: int, strategy: ChunkStrategy) -> None:
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown chunk strategy {strategy!r}. Choose from {STRATEGIES}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(f"overlap must be between 0 and {chunk_size - 1}, got {overlap}")


_HEADING = re.compile(r"^ {0,3}#{1,6}(?:[ \t]|$)")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")


def _section_ends(text: str) -> Iterator[int]:
    """Start a section at each Markdown ATX heading outside fenced code."""
    offset = 0
    fence = None
    for line in text.splitlines(keepends=True):
        match = _FENCE.match(line)
        if fence:
            if match and match[1].startswith(fence) and not line[match.end() :].strip():
                fence = None
        elif match:
            fence = match[1]
        elif offset and _HEADING.match(line.rstrip("\r\n")):
            yield offset
        offset += len(line)
    yield len(text)


def _anchor(text: str, first: int, last: int) -> int:
    """Find a reproducible cut in [first, last] using a rolling polynomial hash.

    Rank the preceding 32 characters at each cut. Prefer word boundaries, then
    the smallest hash, then the rightmost tie. A shared low-scoring window can
    bring two revisions back into alignment after their offsets diverge.
    """
    width = 32
    base = 1_000_003
    mask = (1 << 64) - 1
    outgoing = pow(base, width, 1 << 64)
    value = 0
    best = None
    cut = last
    start = max(0, first - width)
    for i in range(start, last):
        value = value * base + ord(text[i])
        if i >= start + width:
            value -= ord(text[i - width]) * outgoing
        value &= mask
        if i + 1 >= first:
            rank = (not text[i].isspace(), value, -i)
            if best is None or rank < best:
                best, cut = rank, i + 1
    return cut


def chunk_text(
    text: str,
    chunk_size: int = 512,
    overlap: int = 64,
    *,
    strategy: ChunkStrategy = "fixed",
) -> list[Chunk]:
    """Split into bounded spans with document-relative character offsets.

    Fixed preserves the original whitespace heuristic. Markdown resets fixed
    chunking and overlap at headings. Content-defined cuts choose an anchor
    in the last half of the available stride. Offsets precede whitespace trim.
    """
    validate_chunking(chunk_size, overlap, strategy)
    if not text.strip():
        return []

    chunks = []
    start = 0
    limits = _section_ends(text) if strategy == "markdown" else (len(text),)
    for limit in limits:
        while start < limit:
            end = min(start + chunk_size, limit)
            if end < limit:
                if strategy == "content_defined":
                    end = _anchor(text, end - (chunk_size - overlap) // 2, end)
                else:
                    search_start = max(start, end - 100)
                    boundary = max(
                        text.rfind("\n", search_start, end),
                        text.rfind(" ", search_start, end),
                    )
                    if boundary > start:
                        end = boundary

            content = text[start:end].strip()
            if content:
                chunks.append(Chunk(len(chunks), content, start, end))
            if end == limit:
                start = limit
                break
            start = max(start + 1, end - overlap)

    return chunks
