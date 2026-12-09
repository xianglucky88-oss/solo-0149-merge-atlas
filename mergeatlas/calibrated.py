"""Annotation-calibrated fixed-width batching.

This is the stochastic companion to :func:`mergeatlas.batch.pack`.  Instead of
always replaying the deterministic BPE cut, it enumerates every complete
segmentation that fits the line width and draws one with weights supplied by a
:class:`~mergeatlas.annotation.Calibration` (uniform when no calibration is
given).

Contract
--------
* Every returned success row reconstructs the original text exactly from its
  real tokens; nothing is truncated.
* Mandatory scan piece boundaries and reserved markers are preserved by the
  lattice enumerator; ``boundaries`` reports the token index at each piece end.
* ``offsets`` are original UTF-8 byte ranges for real positions and ``None``
  for padding; ``mask`` is ``True`` exactly on real (source-mapped) slots.
* A width with exactly one complete cut returns that cut directly
  (``source='unique'``).
* If no complete cut fits, an :class:`UnbatchableRow` is returned describing
  the text and its minimum required token count instead of truncating.
"""

import math
import random
from dataclasses import dataclass

from .annotation import Calibration, calibrate
from .lattice import (
    Candidate,
    check_width,
    enumerate_candidates,
    minimum_tokens,
)
from .lexicon import PAD
from .row import Row


@dataclass(frozen=True)
class CalibratedRow(Row):
    """A fixed-width row produced by calibrated sampling.

    The first four fields mirror :class:`~mergeatlas.row.Row` so existing
    helpers such as :func:`mergeatlas.token_ids.actual_ids` keep working.
    """

    segmentation: tuple[int, ...] = ()
    width: int = 0
    candidates: int = 0
    weight: float = 1.0
    probability: float = 1.0
    source: str = 'sampled'  # 'unique' | 'sampled'
    boundaries: tuple[int, ...] = ()
    ok: bool = True
    status: str = 'ok'


@dataclass(frozen=True)
class UnbatchableRow(Row):
    """Marker returned for a text that no width-fitting complete cut covers."""

    text: str = ''
    width: int = 0
    required: int = 0
    reason: str = 'width_too_small'
    ok: bool = False
    status: str = 'unbatchable'


@dataclass(frozen=True)
class Choice:
    """One candidate together with its sampling weight and probability."""

    candidate: Candidate
    weight: float
    probability: float

    @property
    def ids(self) -> tuple[int, ...]:
        return self.candidate.ids


class BatchTooLongError(ValueError):
    """Raised by ``on_unbatchable='raise'`` when a text cannot be batched."""

    def __init__(self, outcome):
        self.outcome = outcome
        super().__init__(
            f'text cannot be batched at width {outcome.width}: '
            f'minimum {outcome.required} tokens required')


def resolve_rng(rng=None, seed=None):
    """Return an object exposing ``random()`` for weighted draws."""
    if rng is not None:
        return rng
    if seed is not None:
        return random.Random(seed)
    return random


def weighted_index(weights, rng=None, seed=None):
    """Draw an index with probability proportional to ``weights``."""
    weights = tuple(weights)
    if not weights:
        raise ValueError('cannot sample from an empty candidate set')
    if any(w <= 0 or not math.isfinite(w) for w in weights):
        raise ValueError('sampling weights must be positive finite numbers')
    generator = resolve_rng(rng, seed)
    total = math.fsum(weights)
    target = generator.random() * total
    cumulative = 0.0
    for index, weight in enumerate(weights):
        cumulative += weight
        if target < cumulative:
            return index
    return len(weights) - 1


def make_row(candidate, width, *, candidate_count, weight, probability, source):
    pads = width - candidate.length
    if pads < 0:
        raise ValueError('candidate exceeds line width')
    ids = candidate.ids + (PAD,) * pads
    mask = (True,) * candidate.length + (False,) * pads
    offsets = tuple((span.start, span.end) for span in candidate.spans) + (None,) * pads
    return CalibratedRow(
        ids=ids,
        mask=mask,
        offsets=offsets,
        dropped=0,
        segmentation=candidate.ids,
        width=width,
        candidates=candidate_count,
        weight=weight,
        probability=probability,
        source=source,
        boundaries=candidate.piece_ends,
        ok=True,
        status='ok',
    )


def unbatchable(text, width, required):
    return UnbatchableRow(
        ids=(), mask=(), offsets=(), dropped=0,
        text=text, width=width, required=required,
    )


def candidate_distribution(text, lexicon, width, calibration=None):
    """Return every fitting candidate with its exact weight/probability."""
    check_width(width)
    candidates = enumerate_candidates(text, lexicon, width)
    if not candidates:
        return ()
    calibration = calibration or Calibration(lexicon, ())
    weights = calibration.weights_for(candidates)
    total = math.fsum(weights)
    return tuple(
        Choice(candidate, weight, weight / total)
        for candidate, weight in zip(candidates, weights)
    )


# Descriptive alias.
distribution = candidate_distribution


def sample_row(text, lexicon, width, calibration=None, *, rng=None, seed=None,
               on_unbatchable='result'):
    """Sample one fixed-width row for a single text.

    Returns :class:`CalibratedRow` on success or :class:`UnbatchableRow` when
    the text cannot be fully segmented within ``width`` (unless
    ``on_unbatchable='raise'``).
    """
    check_width(width)
    if on_unbatchable not in ('result', 'raise'):
        raise ValueError("on_unbatchable must be 'result' or 'raise'")
    candidates = enumerate_candidates(text, lexicon, width)
    if not candidates:
        outcome = unbatchable(text, width, minimum_tokens(text, lexicon))
        if on_unbatchable == 'raise':
            raise BatchTooLongError(outcome)
        return outcome

    calibration = calibration or Calibration(lexicon, ())
    if getattr(calibration, 'lexicon', None) is not None and calibration.lexicon != lexicon:
        raise ValueError('calibration was built for a different lexicon')

    weights = calibration.weights_for(candidates)
    total = math.fsum(weights)
    probabilities = tuple(weight / total for weight in weights)

    if len(candidates) == 1:
        index = 0
        source = 'unique'
    else:
        index = weighted_index(weights, rng=rng, seed=seed)
        source = 'sampled'

    chosen = candidates[index]
    return make_row(
        chosen, width,
        candidate_count=len(candidates),
        weight=weights[index],
        probability=probabilities[index],
        source=source,
    )


def _resolve_calibration(lexicon, annotations, calibration):
    if calibration is not None:
        if not isinstance(calibration, Calibration):
            raise TypeError('calibration must be a Calibration instance')
        if calibration.lexicon != lexicon:
            raise ValueError('calibration was built for a different lexicon')
        return calibration
    if annotations:
        return calibrate(annotations, lexicon)
    return Calibration(lexicon, ())


def calibrated_pack(texts, lexicon, width, annotations=(), *, calibration=None,
                    rng=None, seed=None, on_unbatchable='result'):
    """Pack many texts into calibrated fixed-width rows.

    ``annotations`` are used to build a :class:`Calibration` bound to
    ``lexicon``; alternatively pass a prebuilt ``calibration``.  A single RNG
    stream is shared across all texts when ``rng``/``seed`` is supplied.
    Returns a tuple of :class:`CalibratedRow` / :class:`UnbatchableRow`.
    """
    check_width(width)
    if on_unbatchable not in ('result', 'raise'):
        raise ValueError("on_unbatchable must be 'result' or 'raise'")
    calibration = _resolve_calibration(lexicon, annotations, calibration)
    generator = resolve_rng(rng, seed)
    outcomes = []
    for text in texts:
        outcomes.append(sample_row(
            text, lexicon, width, calibration,
            rng=generator, on_unbatchable=on_unbatchable,
        ))
    return tuple(outcomes)


# API aliases.
pack_calibrated = calibrated_pack
annotated_pack = calibrated_pack
pack_with_annotations = calibrated_pack
pack_annotated = calibrated_pack
calibrated_batch = calibrated_pack
sample_calibrated_row = sample_row
sample_pack_row = sample_row
sample_pack = sample_row
calibrated_sample = sample_row
draw_row = sample_row

# Result-type aliases.
SampledRow = CalibratedRow
AnnotatedRow = CalibratedRow
WeightedRow = CalibratedRow
CalibratedBatchRow = CalibratedRow
Unbatchable = UnbatchableRow
BatchFailure = UnbatchableRow
CannotBatch = UnbatchableRow
TooLongRow = UnbatchableRow
BatchError = BatchTooLongError


def split_outcomes(outcomes):
    """Split a pack result tuple into ``(successful_rows, failures)``."""
    rows = tuple(outcome for outcome in outcomes if getattr(outcome, 'ok', True))
    failures = tuple(outcome for outcome in outcomes if not getattr(outcome, 'ok', True))
    return rows, failures


class Calibrator:
    """Bound calibration/packer facade for repeated use on later texts."""

    def __init__(self, lexicon, annotations=(), *, calibration=None, rng=None, seed=None):
        self.lexicon = lexicon
        self.calibration = _resolve_calibration(lexicon, annotations, calibration)
        self.rng = rng
        self.seed = seed

    def _generator(self):
        return resolve_rng(self.rng, self.seed)

    def sample(self, text, width, *, on_unbatchable='result'):
        return sample_row(
            text, self.lexicon, width, self.calibration,
            rng=self._generator(), on_unbatchable=on_unbatchable,
        )

    def pack(self, texts, width, *, on_unbatchable='result'):
        generator = self._generator()
        return tuple(sample_row(
            text, self.lexicon, width, self.calibration,
            rng=generator, on_unbatchable=on_unbatchable,
        ) for text in texts)

    def distribution(self, text, width):
        return candidate_distribution(text, self.lexicon, width, self.calibration)

    def __call__(self, texts, width, *, on_unbatchable='result'):
        return self.pack(texts, width, on_unbatchable=on_unbatchable)


AnnotatedBatcher = Calibrator
CalibratedPacker = Calibrator
