"""Enumerate every complete tokenization allowed by one lexicon.

The deterministic :func:`mergeatlas.encode.encode` realizes the BPE merge
order and therefore returns a single cut.  A vocabulary (byte ids, reserved
marker ids and learned merge ids) can nevertheless cover one text in several
ways.  This module builds the full segmentation lattice while keeping the
mandatory structure produced by :func:`mergeatlas.scan.pieces`:

* reserved markers stay atomic and keep their stable id;
* whitespace-class runs and ordinary runs are never crossed by a token edge;
* every candidate spans the whole original UTF-8 byte range.

Candidates are only materialized when their token count fits the requested
line width, so a text whose shortest complete cut is longer than the width is
reported as having no batchable segmentation.
"""

from dataclasses import dataclass

from .expand import emit_bytes
from .lexicon import PAD
from .scan import pieces
from .span import Span


@dataclass(frozen=True)
class PieceLayout:
    """One mandatory scan piece with its global UTF-8 byte interval."""

    text: str
    protected: bool
    start: int
    end: int
    raw: bytes


@dataclass(frozen=True)
class Candidate:
    """One complete segmentation of a text.

    ``spans`` are ordered :class:`~mergeatlas.span.Span` values using byte
    offsets into the original text's UTF-8 encoding; adjacent spans are
    contiguous and their concatenation is the whole text.  ``piece_ends``
    gives the token index (exclusive) at which each mandatory scan piece
    ends, exposing the preserved segment boundaries.
    """

    spans: tuple[Span, ...]
    raw: bytes
    piece_ends: tuple[int, ...] = ()

    @property
    def ids(self) -> tuple[int, ...]:
        return tuple(span.token for span in self.spans)

    @property
    def length(self) -> int:
        return len(self.spans)

    def decoded(self, lexicon):
        from .decode import decode

        return decode(self.ids, lexicon)


def vocabulary_surfaces(lexicon):
    """Map each token's exact UTF-8 byte surface to its id(s).

    Usually one id per surface; duplicate expansions are kept as separate
    ids because a segmentation is a sequence of token ids.  Ids are sorted
    ascending for canonical enumeration order.
    """
    surfaces: dict[bytes, list[int]] = {}
    limit = lexicon.first_merge + len(lexicon.pairs)
    for token in range(limit):
        if token == PAD:
            continue
        surface = b''.join(emit_bytes((token,), lexicon))
        surfaces.setdefault(surface, []).append(token)
    return {surface: tuple(ids) for surface, ids in surfaces.items()}


def piece_layout(text, lexicon):
    """Return scan pieces annotated with global byte offsets."""
    if not isinstance(text, str):
        raise TypeError('text must be a string')
    layout = []
    position = 0
    for run, protected in pieces(text, lexicon.reserved):
        raw = run.encode('utf-8')
        layout.append(PieceLayout(run, protected, position, position + len(raw), raw))
        position += len(raw)
    if position != len(text.encode('utf-8')):
        raise ValueError('piece layout does not cover the whole text')
    return tuple(layout)


def check_width(width):
    if type(width) is not int or width < 0:
        raise ValueError('invalid line width')


def _ordinary_paths(piece, surfaces, width):
    """All token paths covering one ordinary piece with <= ``width`` tokens.

    A path is a tuple of ``(token_id, relative_start, relative_end)`` edges
    with coordinates relative to the piece's UTF-8 bytes.
    """
    raw = piece.raw
    size = len(raw)
    dp: list[list[tuple]] = [[] for _ in range(size + 1)]
    dp[0].append(())
    for start in range(size):
        paths = dp[start]
        if not paths:
            continue
        for end in range(start + 1, size + 1):
            ids = surfaces.get(raw[start:end])
            if not ids:
                continue
            for token in ids:
                for path in paths:
                    if len(path) + 1 <= width:
                        dp[end].append(path + ((token, start, end),))
    return tuple(dp[size])


def minimum_tokens(text, lexicon):
    """Smallest number of vocabulary tokens covering the whole text.

    Mandatory piece boundaries are respected.  Byte ids guarantee a
    finite answer for every UTF-8-encodable text.
    """
    surfaces = vocabulary_surfaces(lexicon)
    total = 0
    for piece in piece_layout(text, lexicon):
        if piece.protected:
            total += 1
            continue
        raw = piece.raw
        size = len(raw)
        best = [size + 1] * (size + 1)
        best[0] = 0
        for start in range(size):
            if best[start] > size:
                continue
            for end in range(start + 1, size + 1):
                if raw[start:end] in surfaces:
                    best[end] = min(best[end], best[start] + 1)
        total += best[size]
    return total


def enumerate_candidates(text, lexicon, width):
    """Return all complete segmentations of ``text`` with ``len(ids) <= width``.

    The result is a tuple of :class:`Candidate` sorted by token id sequence
    for deterministic ordering.  An empty tuple means no complete cut fits
    the width (the text cannot be batched without truncation).
    """
    check_width(width)
    layout = piece_layout(text, lexicon)
    surfaces = vocabulary_surfaces(lexicon)

    piece_options = []
    for piece in layout:
        if piece.protected:
            marker_id = lexicon.reserved.id_for(piece.text)
            options = (((marker_id, 0, len(piece.raw)),),)
        else:
            options = _ordinary_paths(piece, surfaces, width)
        if not options:
            return ()
        piece_options.append(options)

    # Combine per-piece paths while respecting the global token budget.
    combined = [((), 0)]  # (tuple of per-piece paths, total token count)
    for options in piece_options:
        next_combined = []
        for chosen, count in combined:
            for path in options:
                new_count = count + len(path)
                if new_count <= width:
                    next_combined.append((chosen + (path,), new_count))
        combined = next_combined
        if not combined:
            return ()

    raw = text.encode('utf-8')
    candidates = []
    for chosen, _count in combined:
        spans = []
        piece_ends = []
        token_total = 0
        for piece, path in zip(layout, chosen):
            for token, rel_start, rel_end in path:
                spans.append(Span(token, piece.start + rel_start, piece.start + rel_end))
            token_total += len(path)
            piece_ends.append(token_total)
        candidates.append(Candidate(tuple(spans), raw, tuple(piece_ends)))

    candidates.sort(key=lambda candidate: candidate.ids)
    return tuple(candidates)


# Descriptive aliases used by callers that think in terms of "all cuts".
all_segmentations = enumerate_candidates
segmentations = enumerate_candidates
enumerate_segmentations = enumerate_candidates
all_cuts = enumerate_candidates
possible_candidates = enumerate_candidates
all_candidates = enumerate_candidates
