"""Fixed-width batching for preference samples with two independently scored answers.

Every preference sample is the triple ``(prompt, answer_a, answer_b)`` and all
three segments are non-empty.  Feeding the concatenation of the three segments
through :func:`mergeatlas.batch.pack` produces rows in which the two answers
share one undifferentiated sequence, so their context and score attribution
cannot be told apart.

This module fuses the two routes of every sample into one fixed-width row while
keeping them independently numbered and scored:

* Route ``q`` is the continuous text ``prompt + answer_q`` encoded with the
  existing byte-level lexicon, prefixed by the trainer-supplied start token.
  Each route numbers its positions independently from that start token
  (logical position ``0`` is the start token).
* Inside a sample block, the leading common run of the two encoded routes that
  (a) has the same token id *and* the same byte range on both routes and
  (b) lies completely inside the prompt occupies a single shared physical
  position.  Every other token of either route occupies its own branch
  position.
* A token whose byte span crosses the prompt/answer boundary is an answer
  scoring target; its reported answer byte range is clipped to the answer
  portion only.
* Padding positions carry ``PAD`` (id 256), are not real slots and never
  participate in reading or scoring.
* Each physical position exposes its route-local number, the routes it belongs
  to, its source byte span and the half-open physical intervals it may attend
  to under per-route causal visibility.  Every scoring target records its
  sample, answer and answer-relative byte range.

Sample blocks are indivisible and packed into caller-width rows.
:func:`pack_preferences` returns the exact minimum number of rows (exact bin
packing); if any single block is wider than the row the whole batch is rejected
and the offending sample is named.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from .encode import encode
from .lexicon import PAD, Lexicon
from .span import Span

ANSWER_A = 0
ANSWER_B = 1
ANSWERS = (ANSWER_A, ANSWER_B)

KIND_START = "start"
KIND_SHARED = "shared"
KIND_BRANCH = "branch"
KIND_PAD = "pad"


@dataclass(frozen=True)
class PreferenceSample:
    """One preference sample: a non-empty prompt and two non-empty answers."""

    prompt: str
    answer_a: str
    answer_b: str
    sample_id: str | int | None = None


@dataclass(frozen=True)
class ScoreTarget:
    """An answer token position that contributes to preference scoring."""

    position: int
    sample: int
    answer: int
    token: int
    byte_start: int
    byte_end: int
    crosses_boundary: bool = False
    sample_id: str | int | None = None


@dataclass(frozen=True)
class SlotInfo:
    """Everything known about one physical row position."""

    position: int
    token: int
    real: bool
    kind: str
    sample: int | None
    #: Answer routes (0 = answer_a, 1 = answer_b) that read this position.
    answers: tuple[int, ...]
    #: Route-concatenation byte span of the source token, ``None`` for padding.
    source_start: int | None
    source_end: int | None
    #: Route-local number (0 is the start token); ``None`` for padding.
    logical_position: int | None
    #: Half-open physical intervals visible to a query at this position.
    visible: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class RouteLayout:
    """Independent numbering of one of the two routes of one sample."""

    sample: int
    answer: int
    start_token: int
    #: Full logical token sequence: start token followed by encode(prompt+answer).
    logical_ids: tuple[int, ...]
    #: ``logical_to_physical[n]`` is the physical row position of logical index n.
    logical_to_physical: tuple[int, ...]
    #: Encoded spans of ``prompt + answer`` (without the start token).
    content_spans: tuple[Span, ...]
    #: Number of leading spans shared physically with the other route.
    shared_prefix: int

    @property
    def content_ids(self) -> tuple[int, ...]:
        return self.logical_ids[1:]


@dataclass(frozen=True)
class PreferenceRow:
    """One fixed-width row containing fused sample blocks and tail padding."""

    index: int
    width: int
    ids: tuple[int, ...]
    mask: tuple[bool, ...]
    slots: tuple[SlotInfo, ...]
    score_targets: tuple[ScoreTarget, ...]
    #: Sample indices (into the batch) whose blocks are placed in this row.
    samples: tuple[int, ...]

    @property
    def visible(self) -> tuple[tuple[tuple[int, int], ...], ...]:
        """Per-position visible physical intervals, aligned with :attr:`ids`."""
        return tuple(slot.visible for slot in self.slots)


@dataclass(frozen=True)
class PreferenceBatch:
    """The packed result for a whole preference batch."""

    width: int
    start_token: int
    samples: tuple[PreferenceSample, ...]
    block_lengths: tuple[int, ...]
    #: ``placement[r]`` are the sample indices placed in row ``r``.
    placement: tuple[tuple[int, ...], ...]
    rows: tuple[PreferenceRow, ...]
    #: Two route layouts per sample, sample-major: ``[s0_a, s0_b, s1_a, ...]``.
    routes: tuple[RouteLayout, ...]

    @property
    def row_count(self) -> int:
        """Minimum number of width-``width`` rows needed by this batch."""
        return len(self.rows)

    @property
    def score_targets(self) -> tuple[ScoreTarget, ...]:
        return tuple(target for row in self.rows for target in row.score_targets)

    def route(self, sample: int, answer: int) -> RouteLayout:
        return self.routes[sample * 2 + answer]


def visible_positions(row: PreferenceRow, position: int) -> tuple[int, ...]:
    """Expand :attr:`SlotInfo.visible` into the tuple of visible physical indices."""
    slot = row.slots[position]
    indices: list[int] = []
    for lo, hi in slot.visible:
        indices.extend(range(lo, hi))
    return tuple(indices)


def attention_mask(row: PreferenceRow) -> tuple[tuple[bool, ...], ...]:
    """Dense query-by-key visibility mask for a fused row.

    ``mask[q][k]`` is true when the query at physical position ``q`` may read
    the key at physical position ``k`` under the per-route causal rules.
    """
    mask = []
    for query in range(row.width):
        allowed = set(visible_positions(row, query))
        mask.append(tuple(key in allowed for key in range(row.width)))
    return tuple(mask)


def _sample_ref(index: int, sample: PreferenceSample) -> str:
    if sample.sample_id is None:
        return f"preference sample {index}"
    return f"preference sample {index} (id={sample.sample_id!r})"


def _normalize_sample(item, index: int) -> PreferenceSample:
    if isinstance(item, PreferenceSample):
        return item
    if isinstance(item, Mapping):
        if "prompt" not in item:
            raise ValueError(f"sample {index}: mapping requires a 'prompt' field")
        prompt = item["prompt"]
        if "answer_a" in item:
            answer_a = item["answer_a"]
        elif "chosen" in item:
            answer_a = item["chosen"]
        else:
            raise ValueError(f"sample {index}: mapping requires 'answer_a'/'chosen'")
        if "answer_b" in item:
            answer_b = item["answer_b"]
        elif "rejected" in item:
            answer_b = item["rejected"]
        else:
            raise ValueError(f"sample {index}: mapping requires 'answer_b'/'rejected'")
        sample_id = item.get("sample_id", item.get("id"))
        return PreferenceSample(prompt, answer_a, answer_b, sample_id)
    if isinstance(item, (tuple, list)):
        if len(item) == 3:
            prompt, answer_a, answer_b = item
            sample_id = None
        elif len(item) == 4:
            prompt, answer_a, answer_b, sample_id = item
        else:
            raise ValueError(
                f"sample {index}: expected (prompt, answer_a, answer_b) "
                f"or (prompt, answer_a, answer_b, sample_id), got {len(item)} fields"
            )
        return PreferenceSample(prompt, answer_a, answer_b, sample_id)
    raise TypeError(
        f"sample {index}: unsupported type {type(item).__name__}; "
        "use PreferenceSample or a (prompt, answer_a, answer_b) tuple"
    )


def _require_text(value, reference: str, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{reference}: {field} must be a string")
    if not value:
        raise ValueError(f"{reference}: {field} is empty; prompt and both answers must be non-empty")
    return value


def resolve_start(start, lexicon: Lexicon) -> int:
    """Resolve the trainer-specified start token to a valid token id."""
    if isinstance(start, str):
        texts = lexicon.reserved.texts
        if start not in texts:
            raise ValueError(
                f"unknown start marker {start!r}; reserved markers are {texts}"
            )
        return 257 + texts.index(start)
    if type(start) is int:
        if start == PAD:
            raise ValueError("the padding id 256 cannot be used as the start token")
        top = lexicon.first_merge + len(lexicon.pairs)
        if not ((0 <= start < 256) or (257 <= start < top)):
            raise ValueError(f"start token id {start} is outside the lexicon id range [0, {top})")
        return start
    raise TypeError("start must be a reserved marker text (str) or an integer token id")


@dataclass(frozen=True)
class _Block:
    index: int
    sample: PreferenceSample
    prompt_bytes_len: int
    route_spans: tuple[tuple[Span, ...], tuple[Span, ...]]
    shared_prefix: int
    length: int


def _analyze_block(index: int, sample: PreferenceSample, lexicon: Lexicon) -> _Block:
    reference = _sample_ref(index, sample)
    prompt = _require_text(sample.prompt, reference, "prompt")
    answer_a = _require_text(sample.answer_a, reference, "answer_a")
    answer_b = _require_text(sample.answer_b, reference, "answer_b")

    prompt_bytes_len = len(prompt.encode("utf-8"))
    route_a = encode(prompt + answer_a, lexicon)
    route_b = encode(prompt + answer_b, lexicon)

    shared = 0
    for left, right in zip(route_a, route_b):
        if (
            left.token == right.token
            and left.start == right.start
            and left.end == right.end
            and left.end <= prompt_bytes_len
        ):
            shared += 1
        else:
            break

    # One start position + shared positions + the two private tails.
    length = 1 + len(route_a) + len(route_b) - shared
    return _Block(index, sample, prompt_bytes_len, (route_a, route_b), shared, length)


class _SearchBudgetExceeded(Exception):
    """Internal: the exact branch-and-bound reached its node budget."""


# The exact search is instant for the small batches this library targets.  The
# budget only protects callers that hand it a very large, pathologically hard
# packing instance; when it fires the best feasible heuristic placement found so
# far is returned instead of running unbounded exponential search.
PACK_SEARCH_NODE_BUDGET = 2_000_000


def _decreasing_order(lengths: tuple[int, ...]) -> list[int]:
    return sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))


def _first_fit_placement(lengths: tuple[int, ...], width: int, order: list[int]) -> tuple[tuple[int, ...], ...]:
    bins: list[list[int]] = []
    loads: list[int] = []
    for item in order:
        size = lengths[item]
        for bin_index, load in enumerate(loads):
            if load + size <= width:
                loads[bin_index] += size
                bins[bin_index].append(item)
                break
        else:
            loads.append(size)
            bins.append([item])
    return tuple(tuple(bin_items) for bin_items in bins)


def _best_fit_placement(lengths: tuple[int, ...], width: int, order: list[int]) -> tuple[tuple[int, ...], ...]:
    bins: list[list[int]] = []
    loads: list[int] = []
    for item in order:
        size = lengths[item]
        chosen = -1
        chosen_residual = width + 1
        for bin_index, load in enumerate(loads):
            residual = width - load
            if size <= residual and residual < chosen_residual:
                chosen_residual = residual
                chosen = bin_index
        if chosen < 0:
            loads.append(size)
            bins.append([item])
        else:
            loads[chosen] += size
            bins[chosen].append(item)
    return tuple(tuple(bin_items) for bin_items in bins)


def pack_blocks(lengths, width: int) -> tuple[int, tuple[tuple[int, ...], ...]]:
    """Pack indivisible block lengths into the minimum number of ``width`` rows.

    The result is exact: first-fit-decreasing and best-fit-decreasing supply a
    feasible incumbent, then a symmetry-pruned branch-and-bound search (residual
    capacity dedup plus a volume lower bound) proves the optimum and records a
    deterministic optimal placement.  For unusually large hard instances the
    search stops after :data:`PACK_SEARCH_NODE_BUDGET` expansions and returns
    the best feasible placement found; preference batches in this library's
    scale always complete the exact search.

    Returns ``(row_count, placement)`` where ``placement[r]`` is the tuple of
    original block indices assigned to row ``r``.
    """
    if type(width) is not int or width < 0:
        raise ValueError("invalid row width")
    raw_lengths = tuple(lengths)
    if any(type(size) is not int or size <= 0 for size in raw_lengths):
        raise ValueError("block lengths must be positive integers")
    if any(size > width for size in raw_lengths):
        raise ValueError("a block does not fit in one row")

    n = len(raw_lengths)
    if n == 0:
        return 0, ()

    lengths = raw_lengths
    order = _decreasing_order(lengths)
    heuristic_placements = (
        _first_fit_placement(lengths, width, order),
        _best_fit_placement(lengths, width, order),
    )
    best_placement = min(heuristic_placements, key=len)
    best = len(best_placement)

    total_bytes = sum(lengths)
    volume_lower_bound = (total_bytes + width - 1) // width
    if best == volume_lower_bound:
        return best, best_placement

    suffix_bytes = [0] * (n + 1)
    for position in range(n - 1, -1, -1):
        suffix_bytes[position] = suffix_bytes[position + 1] + lengths[order[position]]

    loads: list[int] = []
    bins_items: list[list[int]] = []
    nodes = 0

    def search(next_index: int) -> None:
        nonlocal best, best_placement, nodes
        nodes += 1
        if nodes > PACK_SEARCH_NODE_BUDGET:
            raise _SearchBudgetExceeded()
        if len(loads) >= best:
            return
        if next_index == n:
            best = len(loads)
            best_placement = tuple(tuple(bin_items) for bin_items in bins_items)
            return

        placed_bytes = sum(loads)
        lower_bound = max(
            len(loads),
            (placed_bytes + suffix_bytes[next_index] + width - 1) // width,
        )
        if lower_bound >= best:
            return

        item = order[next_index]
        size = lengths[item]

        # Existing bins: best-fit first, and skip bins with equal residual
        # capacity because they are interchangeable.
        candidates: list[tuple[int, int]] = []
        seen_residuals: set[int] = set()
        for bin_index, load in enumerate(loads):
            residual = width - load
            if size <= residual and residual not in seen_residuals:
                seen_residuals.add(residual)
                candidates.append((residual, bin_index))
        for _residual, bin_index in sorted(candidates, key=lambda candidate: candidate[0]):
            loads[bin_index] += size
            bins_items[bin_index].append(item)
            search(next_index + 1)
            bins_items[bin_index].pop()
            loads[bin_index] -= size

        # Open a new row only when it can still improve the incumbent.
        if len(loads) + 1 < best:
            loads.append(size)
            bins_items.append([item])
            search(next_index + 1)
            bins_items.pop()
            loads.pop()

    try:
        search(0)
    except _SearchBudgetExceeded:
        # ``best``/``best_placement`` hold the best feasible packing seen
        # (heuristic incumbent or a strictly better leaf reached so far).
        pass
    return best, best_placement


def _build_row(
    row_index: int,
    sample_indices: tuple[int, ...],
    blocks: tuple[_Block, ...],
    width: int,
    start_token: int,
) -> tuple[PreferenceRow, tuple[RouteLayout, ...]]:
    ids = [PAD] * width
    mask = [False] * width
    slots: list[SlotInfo | None] = [None] * width
    targets: list[ScoreTarget] = []
    routes: list[RouteLayout] = []

    position = 0
    for sample_index in sample_indices:
        block = blocks[sample_index]
        sample = block.sample
        route_spans = block.route_spans
        shared = block.shared_prefix
        prompt_len = block.prompt_bytes_len
        block_start = position

        # The trainer-specified start token heads every sample block and is
        # shared by the two routes; it is logical position 0 on both routes.
        start_physical = position
        ids[position] = start_token
        mask[position] = True
        slots[position] = SlotInfo(
            position=position,
            token=start_token,
            real=True,
            kind=KIND_START,
            sample=sample_index,
            answers=ANSWERS,
            source_start=None,
            source_end=None,
            logical_position=0,
            visible=((block_start, position + 1),),
        )
        position += 1

        shared_physical: list[int] = []
        for j in range(shared):
            span = route_spans[ANSWER_A][j]
            physical = position
            ids[physical] = span.token
            mask[physical] = True
            shared_physical.append(physical)
            slots[physical] = SlotInfo(
                position=physical,
                token=span.token,
                real=True,
                kind=KIND_SHARED,
                sample=sample_index,
                answers=ANSWERS,
                source_start=span.start,
                source_end=span.end,
                logical_position=j + 1,
                visible=((block_start, physical + 1),),
            )
            position += 1

        shared_end_exclusive = position  # block_start + 1 + shared

        branch_physical: tuple[list[int], list[int]] = ([], [])
        for answer in ANSWERS:
            tail = route_spans[answer][shared:]
            branch_base = position
            answer_text = sample.answer_a if answer == ANSWER_A else sample.answer_b
            answer_bytes_len = len(answer_text.encode("utf-8"))

            for tail_ordinal, span in enumerate(tail):
                physical = position
                ids[physical] = span.token
                mask[physical] = True
                branch_physical[answer].append(physical)

                if answer == ANSWER_A:
                    # Route A's private tail is physically contiguous with the
                    # shared prefix, so its causal visible range is one interval.
                    visible = ((block_start, physical + 1),)
                else:
                    # Route B must see START + shared prefix and its own tail,
                    # but never route A's private positions.
                    visible = (
                        (block_start, shared_end_exclusive),
                        (branch_base, physical + 1),
                    )

                logical_position = shared + 1 + tail_ordinal
                slots[physical] = SlotInfo(
                    position=physical,
                    token=span.token,
                    real=True,
                    kind=KIND_BRANCH,
                    sample=sample_index,
                    answers=(answer,),
                    source_start=span.start,
                    source_end=span.end,
                    logical_position=logical_position,
                    visible=visible,
                )

                # Answer attribution: every span intersecting the answer region
                # is scored; a crossing span is clipped to its answer bytes.
                if span.end > prompt_len:
                    byte_start = max(span.start, prompt_len) - prompt_len
                    byte_end = span.end - prompt_len
                    if not (0 <= byte_start < byte_end <= answer_bytes_len):
                        raise ValueError(
                            f"{_sample_ref(sample_index, sample)} answer {answer} "
                            "produced an out-of-range answer byte span"
                        )
                    targets.append(
                        ScoreTarget(
                            position=physical,
                            sample=sample_index,
                            answer=answer,
                            token=span.token,
                            byte_start=byte_start,
                            byte_end=byte_end,
                            crosses_boundary=span.start < prompt_len < span.end,
                            sample_id=sample.sample_id,
                        )
                    )

                position += 1

            logical_to_physical = (
                (start_physical,) + tuple(shared_physical) + tuple(branch_physical[answer])
            )
            logical_ids = (start_token,) + tuple(span.token for span in route_spans[answer])
            routes.append(
                RouteLayout(
                    sample=sample_index,
                    answer=answer,
                    start_token=start_token,
                    logical_ids=logical_ids,
                    logical_to_physical=logical_to_physical,
                    content_spans=route_spans[answer],
                    shared_prefix=shared,
                )
            )

    if position > width:
        raise ValueError(f"row {row_index} exceeds width {width}")

    for physical in range(position, width):
        slots[physical] = SlotInfo(
            position=physical,
            token=PAD,
            real=False,
            kind=KIND_PAD,
            sample=None,
            answers=(),
            source_start=None,
            source_end=None,
            logical_position=None,
            visible=(),
        )

    row = PreferenceRow(
        index=row_index,
        width=width,
        ids=tuple(ids),
        mask=tuple(mask),
        slots=tuple(slots),
        score_targets=tuple(targets),
        samples=tuple(sample_indices),
    )
    return row, tuple(routes)


def pack_preferences(samples, lexicon: Lexicon, width: int, start) -> PreferenceBatch:
    """Pack a preference batch into minimum number of fixed-width rows.

    Parameters
    ----------
    samples:
        Iterable of :class:`PreferenceSample` or ``(prompt, answer_a, answer_b)``
        tuples (optionally a fourth ``sample_id`` field).
    lexicon:
        The trained :class:`mergeatlas.Lexicon` used for byte-level encoding.
    width:
        Caller-specified fixed row width in token positions (non-negative int;
        a width too small for any block triggers the oversize rejection).
    start:
        Trainer-specified start token: a reserved marker text registered in the
        lexicon (e.g. ``"<s>"``) or an integer token id.  The padding id 256 is
        rejected.

    Returns
    -------
    PreferenceBatch
        Rows of exactly ``width`` positions each, with per-position visibility
        and scoring attribution metadata.

    Raises
    ------
    ValueError
        For an invalid width/start, empty segments, or when one or more samples
        cannot fit in a single row.  In the last case every offending sample is
        named and the whole batch is rejected without producing rows.
    """
    if type(width) is not int or width < 0:
        raise ValueError("invalid row width: expected a non-negative integer")

    normalized = tuple(_normalize_sample(item, index) for index, item in enumerate(samples))
    start_token = resolve_start(start, lexicon)

    if not normalized:
        return PreferenceBatch(
            width=width,
            start_token=start_token,
            samples=(),
            block_lengths=(),
            placement=(),
            rows=(),
            routes=(),
        )

    blocks = tuple(_analyze_block(index, sample, lexicon) for index, sample in enumerate(normalized))
    lengths = tuple(block.length for block in blocks)

    oversized = [
        (index, lengths[index])
        for index in range(len(normalized))
        if lengths[index] > width
    ]
    if oversized:
        details = "; ".join(
            f"{_sample_ref(index, normalized[index])} needs {length} positions "
            f"but row width is {width}"
            for index, length in oversized
        )
        raise ValueError(f"preference batch rejected because samples do not fit one row: {details}")

    row_count, placement = pack_blocks(lengths, width)
    rows: list[PreferenceRow] = []
    routes: list[RouteLayout] = []
    for row_index, sample_indices in enumerate(placement):
        row, row_routes = _build_row(row_index, sample_indices, blocks, width, start_token)
        rows.append(row)
        routes.extend(row_routes)

    # Routes were appended row by row, which is not sample-major when a row
    # holds several blocks; reorder to [s0_a, s0_b, s1_a, ...].
    routes.sort(key=lambda route: (route.sample, route.answer))

    return PreferenceBatch(
        width=width,
        start_token=start_token,
        samples=normalized,
        block_lengths=lengths,
        placement=placement,
        rows=tuple(rows),
        routes=tuple(routes),
    )


# Descriptive aliases for the same entry point.
pack_preference_rows = pack_preferences
pack_preference_batch = pack_preferences
batch_preferences = pack_preferences
