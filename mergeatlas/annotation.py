"""Tokenization annotations and fragment-transfer calibration.

An :class:`Annotation` is one labeled complete cut of a text under the same
lexicon, recorded together with the line width it was produced for and a
positive relative weight.  The :class:`Calibration` turns a collection of
annotations into additive sampling weights over the candidates enumerated by
:mod:`mergeatlas.lattice`.

Preference transfer works by exact fragment matching: an annotation supports
the pattern ``(fragment bytes, token id sequence)``.  When a later text is
segmented, every candidate that contains that pattern as a contiguous token
sub-sequence (including the same fragment inside an otherwise unannotated
text) receives the annotation's weight per occurrence.  Every candidate keeps
a positive base weight, so non-annotated cuts that fit the line width still
have a chance to be drawn; raising an annotation's weight can only strengthen
the candidates carrying its pattern.
"""

import math
from dataclasses import dataclass
from collections.abc import Iterable

from .expand import emit_bytes
from .lattice import enumerate_candidates
from .lexicon import PAD


@dataclass(frozen=True, init=False)
class Annotation:
    """A calibrated tokenization label.

    Parameters
    ----------
    text:
        The annotated fragment/text.  Its UTF-8 bytes are the transfer key.
    tokens:
        The chosen complete segmentation as token ids (``int``) or token
        surface strings (``str``, encoded as UTF-8 and resolved through the
        lexicon).  The sequence must reconstruct ``text`` and must be one of
        the complete cuts fitting ``width``.  The keyword aliases
        ``cuts`` and ``segmentation`` are accepted as well.
    width:
        The line width (token slots) the annotation was made under; alias
        ``line_width``.
    weight:
        Positive relative annotation weight; larger values tilt sampling more
        strongly toward the supported cut; alias ``relative_weight``.
    """

    text: str
    tokens: tuple[object, ...]
    width: int
    weight: float = 1.0

    def __init__(self, text, tokens=None, width=None, weight=1.0, *,
                 cuts=None, segmentation=None, line_width=None,
                 relative_weight=None):
        cut = tokens if tokens is not None else (
            cuts if cuts is not None else segmentation)
        if cut is None:
            raise TypeError('Annotation requires a token segmentation '
                            '(tokens, cuts or segmentation)')
        budget = width if width is not None else line_width
        if budget is None:
            raise TypeError('Annotation requires a line width (width)')
        rel_weight = weight if relative_weight is None else relative_weight

        if not isinstance(text, str):
            raise TypeError('annotation text must be a string')
        if type(budget) is not int or budget < 0:
            raise ValueError('annotation width must be a nonnegative integer')
        if isinstance(rel_weight, bool) or not isinstance(rel_weight, (int, float)) or \
                not math.isfinite(rel_weight) or rel_weight <= 0:
            raise ValueError('annotation weight must be a positive finite number')
        cut_tuple = tuple(cut)
        if not all(isinstance(part, (int, str)) and not isinstance(part, bool)
                   for part in cut_tuple):
            raise TypeError('annotation tokens must be token ids or surface strings')

        object.__setattr__(self, 'text', text)
        object.__setattr__(self, 'tokens', cut_tuple)
        object.__setattr__(self, 'width', budget)
        object.__setattr__(self, 'weight', rel_weight)

    # Convenient vocabulary matching the Chinese spec wording ("切法").
    @property
    def cuts(self) -> tuple[object, ...]:
        return self.tokens

    @property
    def segmentation(self) -> tuple[object, ...]:
        return self.tokens

    @property
    def relative_weight(self) -> float:
        return self.weight

    @property
    def line_width(self) -> int:
        return self.width

    @classmethod
    def cut(cls, text, cuts, width, weight=1.0):
        """Construct an annotation from an explicit cut."""
        return cls(text, cuts, width, weight)


TokenAnnotation = Annotation
SegmentationAnnotation = Annotation
LabeledCut = Annotation


def coerce_annotation(item):
    """Normalize an :class:`Annotation`, a compact tuple or a mapping.

    Accepted compact tuple forms are ``(text, tokens, width)`` and
    ``(text, tokens, width, weight)``.  Mappings may use the keys
    ``text``, ``tokens``/``cuts``/``segmentation``, ``width``/``line_width``
    and ``weight``/``relative_weight``.
    """
    if isinstance(item, Annotation):
        return item
    if isinstance(item, dict):
        text = item['text']
        cut = item.get('tokens', item.get('cuts', item.get('segmentation')))
        width = item.get('width', item.get('line_width'))
        weight = item.get('weight', item.get('relative_weight', 1.0))
        return Annotation(text, cut, width, weight)
    if isinstance(item, (tuple, list)):
        if len(item) == 3:
            text, tokens, width = item
            return Annotation(text, tokens, width)
        if len(item) == 4:
            text, tokens, width, weight = item
            return Annotation(text, tokens, width, weight)
    raise TypeError('annotation must be an Annotation, a mapping or '
                    '(text, tokens, width[, weight])')


def _resolve_token(part, lexicon, surfaces):
    if isinstance(part, int):
        token = part
        if token == PAD or token < 0 or token >= lexicon.first_merge + len(lexicon.pairs):
            raise ValueError(f'annotation references unknown token id: {token}')
        return token
    surface = part.encode('utf-8')
    ids = surfaces.get(surface)
    if not ids:
        raise ValueError(f'annotation token surface is not in the lexicon: {part!r}')
    if len(ids) > 1:
        raise ValueError(
            f'annotation token surface {part!r} is ambiguous between ids {ids}; '
            'use an explicit token id')
    return ids[0]


@dataclass(frozen=True)
class PreferencePattern:
    fragment: bytes
    ids: tuple[int, ...]
    weight: float
    width: int
    source: Annotation


def normalize_annotation(annotation, lexicon, surfaces=None):
    """Validate an annotation against ``lexicon`` and return its pattern.

    The annotated cut must be a realizable complete candidate at the
    annotation's own line width: this guarantees exact reconstruction,
    mandatory marker atomicity and segment-boundary respect.
    """
    annotation = coerce_annotation(annotation)
    if surfaces is None:
        from .lattice import vocabulary_surfaces
        surfaces = vocabulary_surfaces(lexicon)

    ids = tuple(_resolve_token(part, lexicon, surfaces) for part in annotation.tokens)
    reconstructed = b''.join(chunk for tid in ids for chunk in emit_bytes((tid,), lexicon))
    if reconstructed != annotation.text.encode('utf-8'):
        raise ValueError(
            'annotation segmentation does not reconstruct its text: '
            f'{annotation.text!r} vs {reconstructed!r}')

    valid = {candidate.ids for candidate in
             enumerate_candidates(annotation.text, lexicon, annotation.width)}
    if ids not in valid:
        raise ValueError(
            'annotation cut is not a complete segmentation fitting its line width '
            f'(width={annotation.width}, tokens={ids})')

    return PreferencePattern(
        fragment=annotation.text.encode('utf-8'),
        ids=ids,
        weight=float(annotation.weight),
        width=annotation.width,
        source=annotation,
    )


def pattern_occurrences(pattern, candidate):
    """Number of contiguous occurrences of ``pattern`` inside a candidate."""
    needle = pattern.ids
    size = len(needle)
    haystack = candidate.ids
    if size == 0:
        return 0
    count = 0
    for start in range(len(haystack) - size + 1):
        if haystack[start:start + size] != needle:
            continue
        first = candidate.spans[start]
        last = candidate.spans[start + size - 1]
        if candidate.raw[first.start:last.end] == pattern.fragment:
            count += 1
    return count


# Every candidate receives this positive base weight so that unannotated but
# width-fitting cuts always retain a nonzero sampling probability.
BASE_WEIGHT = 1.0


class Calibration:
    """Weighted fragment-preference model built from annotations."""

    def __init__(self, lexicon, annotations=()):
        self.lexicon = lexicon
        if isinstance(annotations, Annotation):
            annotations = (annotations,)
        if not isinstance(annotations, Iterable) or isinstance(annotations, (str, bytes)):
            raise TypeError('annotations must be an iterable of Annotation records')
        self.annotations = tuple(coerce_annotation(item) for item in annotations)
        surfaces = None
        patterns = []
        for annotation in self.annotations:
            if surfaces is None:
                from .lattice import vocabulary_surfaces
                surfaces = vocabulary_surfaces(lexicon)
            patterns.append(normalize_annotation(annotation, lexicon, surfaces))
        self.patterns = tuple(patterns)

    def score(self, candidate):
        """Raw additive annotation support for one candidate (>= 0)."""
        return sum(pattern.weight * pattern_occurrences(pattern, candidate)
                   for pattern in self.patterns)

    def weights_for(self, candidates):
        """Sampling weights (base + annotation support) for candidates."""
        return tuple(BASE_WEIGHT + self.score(candidate) for candidate in candidates)

    def probabilities(self, candidates):
        weights = self.weights_for(candidates)
        total = math.fsum(weights)
        return tuple(weight / total for weight in weights)

    def __len__(self):
        return len(self.patterns)

    def __repr__(self):
        return f'Calibration(patterns={len(self.patterns)}, annotations={len(self.annotations)})'


# Descriptive aliases.
PreferenceModel = Calibration
CalibratedPreferences = Calibration


def calibrate(annotations, lexicon):
    """Build a :class:`Calibration` from annotations bound to one lexicon."""
    return Calibration(lexicon, annotations)


build_calibration = calibrate
calibrate_annotations = calibrate
