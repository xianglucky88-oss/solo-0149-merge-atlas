"""Contract tests for mergeatlas.preference.

Runs both under pytest (functions named ``test_*``) and standalone::

    python3 -B tests/test_preference.py

The suite is deliberately strict about the fused-row contract: shared prompt
positions, per-route numbering/visibility, answer byte attribution including
boundary-crossing tokens, exact minimum row count, and whole-batch rejection.
"""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mergeatlas import (  # noqa: E402
    CorpusEntry,
    PreferenceSample,
    attention_mask,
    decode,
    fit,
    pack_blocks,
    pack_preferences,
    visible_positions,
)
from mergeatlas.lexicon import PAD  # noqa: E402
from mergeatlas.preference import _analyze_block  # noqa: E402


def byte_lexicon(markers=("<s>",)):
    return fit([], 0, markers=markers)


def trained_lexicon():
    return fit(
        [CorpusEntry("aa bb", 4), CorpusEntry("ab", 3), CorpusEntry("湾湾 x", 2)],
        5,
        markers=("<s>", "[r]"),
    )


def row_of(batch, sample_index):
    for row in batch.rows:
        if sample_index in row.samples:
            return row
    raise AssertionError(f"sample {sample_index} has no row")


def brute_force_min_bins(lengths, width):
    """Exact subset-DP reference for bin packing (3^n, tests only)."""
    n = len(lengths)
    size = [0] * (1 << n)
    for mask in range(1, 1 << n):
        low = mask & -mask
        i = low.bit_length() - 1
        size[mask] = size[mask ^ low] + lengths[i]
    inf = n + 1
    dp = [inf] * (1 << n)
    dp[0] = 0
    for mask in range(1, 1 << n):
        sub = mask
        while sub:
            if size[sub] <= width:
                dp[mask] = min(dp[mask], 1 + dp[mask ^ sub])
            sub = (sub - 1) & mask
    return dp[(1 << n) - 1]


def assert_full_invariants(batch, samples, lexicon):
    width = batch.width
    placed = []
    for row in batch.rows:
        assert row.width == width
        assert len(row.ids) == width == len(row.mask) == len(row.slots)
        real_count = sum(1 for flag in row.mask if flag)
        assert row.ids[real_count:] == (PAD,) * (width - real_count)
        assert row.mask[real_count:] == (False,) * (width - real_count)
        for p, slot in enumerate(row.slots):
            assert slot.position == p
            assert slot.token == row.ids[p]
            if p >= real_count:
                assert slot.real is False and slot.kind == "pad"
                assert slot.token == PAD and slot.visible == ()
                assert slot.logical_position is None and slot.answers == ()
                assert slot.source_start is None and slot.source_end is None
            else:
                assert slot.real is True and slot.kind in ("start", "shared", "branch")
                assert slot.logical_position is not None
        placed.extend(row.samples)
        for target in row.score_targets:
            slot = row.slots[target.position]
            assert slot.kind == "branch"
            assert target.answer in slot.answers
            assert target.token == slot.token == row.ids[target.position]
            assert 0 <= target.byte_start < target.byte_end
    assert sorted(placed) == list(range(len(samples)))
    assert tuple(row.samples for row in batch.rows) == batch.placement
    assert batch.row_count == len(batch.rows)

    assert len(batch.routes) == 2 * len(samples)
    for si, sample in enumerate(samples):
        row = row_of(batch, si)
        for answer in (0, 1):
            text = sample.prompt + (sample.answer_a if answer == 0 else sample.answer_b)
            raw_answer = (sample.answer_a if answer == 0 else sample.answer_b).encode("utf-8")
            route = batch.route(si, answer)
            assert route.sample == si and route.answer == answer
            assert route.start_token == batch.start_token
            assert route.logical_ids[0] == batch.start_token
            assert len(route.logical_to_physical) == len(route.logical_ids)
            for n, physical in enumerate(route.logical_to_physical):
                assert row.ids[physical] == route.logical_ids[n]
                assert row.slots[physical].logical_position == n
                # The visible set of a route position is exactly its causal prefix.
                assert set(visible_positions(row, physical)) == set(
                    route.logical_to_physical[: n + 1]
                )
            # Token content is the complete prompt followed by this route's answer.
            assert decode(route.content_ids, lexicon) == text

            targets = [t for t in batch.score_targets if t.sample == si and t.answer == answer]
            # Answer-scoring ranges tile the whole answer byte string exactly;
            # a crossing token is clipped to its answer-side bytes.
            assert targets, "every non-empty answer must yield scoring targets"
            assert targets[0].byte_start == 0
            for prev, nxt in zip(targets, targets[1:]):
                assert prev.byte_end == nxt.byte_start
            assert targets[-1].byte_end == len(raw_answer)
            for target in targets:
                assert raw_answer[target.byte_start:target.byte_end] != b""

    # Dense mask agrees with the interval metadata and never lets a route see
    # the other route's private branch.
    for row in batch.rows:
        mask = attention_mask(row)
        assert len(mask) == width and all(len(row) == width for row in mask)
        for q in range(width):
            assert mask[q] == tuple(k in set(visible_positions(row, q)) for k in range(width))


def test_basic_shared_prefix_layout():
    model = byte_lexicon()
    sample = PreferenceSample("ab", "cd", "ce", sample_id="basic")
    batch = pack_preferences([sample], model, 16, "<s>")
    assert batch.row_count == 1
    assert batch.block_lengths == (7,)
    row = batch.rows[0]
    assert row.ids[:7] == (257, 97, 98, 99, 100, 99, 101)
    assert row.mask == (True,) * 7 + (False,) * 9
    kinds = [slot.kind for slot in row.slots[:7]]
    assert kinds == ["start", "shared", "shared", "branch", "branch", "branch", "branch"]
    # The shared prompt bytes occupy exactly one position each.
    assert [(s.position, s.token, s.answers) for s in row.slots[1:3]] == [
        (1, 97, (0, 1)),
        (2, 98, (0, 1)),
    ]
    # Independent numbering from the start token.
    assert [s.logical_position for s in row.slots[:7]] == [0, 1, 2, 3, 4, 3, 4]
    route_a = batch.route(0, 0)
    route_b = batch.route(0, 1)
    assert route_a.logical_to_physical == (0, 1, 2, 3, 4)
    assert route_b.logical_to_physical == (0, 1, 2, 5, 6)
    assert route_a.shared_prefix == route_b.shared_prefix == 2
    # Visibility: route B's tail skips route A's private positions (3, 4).
    assert row.slots[3].visible == ((0, 4),)
    assert row.slots[5].visible == ((0, 3), (5, 6))
    assert row.slots[6].visible == ((0, 3), (5, 7))
    assert set(visible_positions(row, 6)) == {0, 1, 2, 5, 6}
    # Scoring attribution.
    assert [(t.position, t.answer, t.byte_start, t.byte_end) for t in row.score_targets] == [
        (3, 0, 0, 1),
        (4, 0, 1, 2),
        (5, 1, 0, 1),
        (6, 1, 1, 2),
    ]
    assert all(not t.crosses_boundary for t in row.score_targets)
    assert_full_invariants(batch, [sample], model)


def test_answer_prefix_is_not_shared_even_when_identical():
    model = byte_lexicon()
    # The two answers share the leading byte 'c', but it is outside the prompt
    # and must therefore occupy two separate positions.
    sample = PreferenceSample("ab", "cd", "cf")
    batch = pack_preferences([sample], model, 32, 257)
    row = batch.rows[0]
    assert batch.block_lengths == (1 + 4 + 4 - 2,) == (7,)
    assert row.ids[:7] == (257, 97, 98, 99, 100, 99, 102)
    assert row.slots[3].kind == "branch" and row.slots[5].kind == "branch"
    assert row.slots[3].token == row.slots[5].token == 99
    assert [(t.position, t.answer) for t in row.score_targets if t.token == 99] == [
        (3, 0),
        (5, 1),
    ]
    assert_full_invariants(batch, [sample], model)


def test_identical_answers_keep_two_independent_branches():
    model = byte_lexicon()
    sample = PreferenceSample("p", "same", "same")
    batch = pack_preferences([sample], model, 32, "<s>")
    row = batch.rows[0]
    # k = 1 shared prompt byte; both answer tails are stored twice.
    assert batch.block_lengths == (1 + 5 + 5 - 1,) == (10,)
    assert len(row.score_targets) == 8  # 4 answer bytes per route
    answers = sorted((t.answer, t.position) for t in row.score_targets)
    assert [answer for answer, _ in answers] == [0] * 4 + [1] * 4
    assert_full_invariants(batch, [sample], model)


def test_cross_boundary_token_is_answer_scored_with_clipped_range():
    model = trained_lexicon()
    sample = PreferenceSample("a", "a bb", "x bb", sample_id="cross")
    batch = pack_preferences([sample], model, 16, "<s>")
    row = batch.rows[0]
    # Route A's first token merges the prompt's final 'a' with the answer's
    # first 'a'; the shared prefix is empty because token/range differ.
    assert batch.block_lengths == (1 + 3 + 4 - 0,) == (8,)
    cross = next(t for t in row.score_targets if t.crosses_boundary)
    assert cross.answer == 0
    assert (cross.byte_start, cross.byte_end) == (0, 1)
    answer_a = sample.answer_a.encode("utf-8")
    # The reported range covers only the answer-side byte of the merge token.
    assert answer_a[cross.byte_start:cross.byte_end] == b"a"
    full_token_bytes = decode((cross.token,), model).encode("utf-8")
    assert full_token_bytes == b"aa"
    # Route B's prompt byte is a private context slot, not a scoring target.
    prompt_only = row.slots[4]
    assert prompt_only.kind == "branch" and prompt_only.token == 97
    assert not any(t.position == 4 for t in row.score_targets)
    assert_full_invariants(batch, [sample], model)


def test_pack_blocks_finds_true_minimum_beating_greedy():
    # Classic multiset whose optimum is 3 rows of exactly 10.
    lengths = (6, 6, 5, 5, 4, 4)
    count, placement = pack_blocks(lengths, 10)
    assert count == 3
    assert count == brute_force_min_bins(lengths, 10)
    assigned = [i for row in placement for i in row]
    assert sorted(assigned) == list(range(len(lengths)))
    for bin_items in placement:
        assert sum(lengths[i] for i in bin_items) <= 10
    assert sorted(sum(lengths[i] for i in row) for row in placement) == [10, 10, 10]

    # A genuine first-fit-decreasing failure: FFD/BFD open 3 rows, the exact
    # optimum is 2 (13+4+3 = 20 and 12+5+3 = 20).
    hard = (5, 13, 4, 3, 3, 12)
    count, placement = pack_blocks(hard, 20)
    assert count == 2 == brute_force_min_bins(hard, 20)
    assert [sum(hard[i] for i in row) for row in placement] == [20, 20]
    assert pack_blocks(hard, 20) == (count, placement)


def test_pack_blocks_budget_fallback_stays_valid_and_fast():
    import time
    import mergeatlas.preference as pref

    # A large hard random instance that keeps the exact search busy; shrink the
    # node budget so the safety valve is exercised deterministically.
    rng = random.Random(7)
    for _ in range(200):
        rng.randint(1, 100)
    lengths = tuple(rng.randint(1, 1000) for _ in range(100))
    width = 1024
    original_budget = pref.PACK_SEARCH_NODE_BUDGET
    pref.PACK_SEARCH_NODE_BUDGET = 20_000
    try:
        started = time.perf_counter()
        count, placement = pack_blocks(lengths, width)
        elapsed = time.perf_counter() - started
    finally:
        pref.PACK_SEARCH_NODE_BUDGET = original_budget
    assert elapsed < 10
    assert len(placement) == count
    assert sorted(i for row in placement for i in row) == list(range(len(lengths)))
    assert all(sum(lengths[i] for i in row) <= width for row in placement)
    assert count <= len(_first_fit_placement_public(lengths, width))


def _first_fit_placement_public(lengths, width):
    from mergeatlas.preference import _decreasing_order, _first_fit_placement

    return _first_fit_placement(lengths, width, _decreasing_order(lengths))


def test_pack_blocks_matches_bruteforce_on_random_lengths():
    rng = random.Random(20261209)
    for n in range(1, 11):
        for _ in range(40):
            width = rng.randint(4, 12)
            lengths = tuple(rng.randint(1, width) for _ in range(n))
            count, placement = pack_blocks(lengths, width)
            assert count == brute_force_min_bins(lengths, width)
            assert len(placement) == count
            assert sorted(i for row in placement for i in row) == list(range(n))
            for row in placement:
                assert sum(lengths[i] for i in row) <= width
            # Deterministic repeat.
            assert pack_blocks(lengths, width) == (count, placement)


def test_end_to_end_multi_sample_minimum_rows():
    model = byte_lexicon()
    # Byte-only lexicon: block length = 1 + len(prompt bytes) + len(a bytes)
    # + len(b bytes).  The six blocks have lengths (6,6,5,5,4,4).
    samples = [
        PreferenceSample("a", "bc", "de"),       # 1+2+2 -> 6
        PreferenceSample("a", "bc", "de"),       # 6
        PreferenceSample("a", "b", "cd"),        # 1+1+2 -> 5
        PreferenceSample("a", "b", "cd"),        # 5
        PreferenceSample("a", "b", "c"),         # 1+1+1 -> 4
        PreferenceSample("a", "b", "c"),         # 4
    ]
    batch = pack_preferences(samples, model, 10, "<s>")
    assert batch.row_count == 3
    assert batch.row_count == brute_force_min_bins(batch.block_lengths, 10)
    assert batch.placement == ((0, 4), (1, 5), (2, 3))
    assert [row.samples for row in batch.rows] == [
        (0, 4),
        (1, 5),
        (2, 3),
    ]
    for row in batch.rows:
        used = sum(batch.block_lengths[i] for i in row.samples)
        assert used <= 10
        if used < 10:
            assert row.ids[used] == PAD
            assert all(token == PAD for token in row.ids[used:])
    assert_full_invariants(batch, samples, model)
    # Every row head is the trainer start token.
    assert all(row.ids[0] == 257 for row in batch.rows)


def test_oversize_sample_rejects_entire_batch_and_names_it():
    model = byte_lexicon()
    good = PreferenceSample("ab", "cd", "ef")
    big_one = PreferenceSample("x" * 30, "y", "z", sample_id="big-one")
    big_two = PreferenceSample("q" * 40, "a", "b")
    try:
        pack_preferences([good, big_one, big_two], model, 10, "<s>")
    except ValueError as exc:
        message = str(exc)
    else:
        raise AssertionError("oversize batch was accepted")
    assert "sample 1 (id='big-one')" in message
    assert "sample 2" in message
    assert "needs 33 positions" in message  # 1 + 30 + 1 + 1
    assert "needs 43 positions" in message  # 1 + 40 + 1 + 1
    assert "width is 10" in message


def test_single_oversize_rejects():
    model = byte_lexicon()
    sample = PreferenceSample("abcdefghij", "a", "b", sample_id="too-long")
    try:
        pack_preferences([sample], model, 8, 0)
    except ValueError as exc:
        assert "too-long" in str(exc) and "needs 13 positions" in str(exc)
    else:
        raise AssertionError("oversize sample was accepted")


def test_invalid_arguments_rejected():
    model = byte_lexicon()
    sample = PreferenceSample("p", "a", "b")
    for bad_width in (-1, 1.0, "8", True, None):
        try:
            pack_preferences([sample], model, bad_width, "<s>")
        except ValueError:
            pass
        else:
            raise AssertionError(f"width {bad_width!r} accepted")
    for bad_start in ("<missing>", 256, -1, 99999, 1.5, None):
        try:
            pack_preferences([sample], model, 8, bad_start)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"start {bad_start!r} accepted")
    for bad_sample in (
        PreferenceSample("", "a", "b"),
        PreferenceSample("p", "", "b"),
        PreferenceSample("p", "a", ""),
        ("", "a", "b"),
        ("p", "a", "b", "id", "extra"),
        12345,
    ):
        try:
            pack_preferences([bad_sample], model, 8, "<s>")
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"bad sample {bad_sample!r} accepted")


def test_tuple_and_mapping_inputs_and_empty_batch():
    model = byte_lexicon()
    # Block lengths are 7 (2+2+2 prompt/answers plus START) and 5 (2+1+1);
    # their sum is exactly the width 12, so the exact minimum is one row.
    batch = pack_preferences(
        [("ab", "cd", "ce"), {"prompt": "xy", "chosen": "m", "rejected": "n", "id": "map"}],
        model,
        12,
        "<s>",
    )
    assert [s.sample_id for s in batch.samples] == [None, "map"]
    assert batch.row_count == 1
    assert batch.placement == ((0, 1),)
    assert_full_invariants(batch, batch.samples, model)

    empty = pack_preferences([], model, 8, "<s>")
    assert empty.row_count == 0 and empty.rows == () and empty.score_targets == ()


def test_deterministic_and_equal():
    samples = [
        PreferenceSample("prompt one", "answer alpha", "answer beta", "a"),
        PreferenceSample("p2", "x", "yy", "b"),
    ]
    model = trained_lexicon()
    first = pack_preferences(samples, model, 40, "<s>")
    second = pack_preferences(list(samples), model, 40, 257)
    assert first == second
    assert first.placement == second.placement


def test_randomized_invariants_across_lexicons_and_widths():
    rng = random.Random(424242)
    alphabet = "ab xy湾"
    for case in range(24):
        lexicon = trained_lexicon() if case % 2 else byte_lexicon()
        n = rng.randint(1, 5)
        samples = []
        for i in range(n):
            prompt = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 8)))
            answer_a = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 8)))
            answer_b = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 8)))
            samples.append(PreferenceSample(prompt, answer_a, answer_b, f"s{i}"))
        blocks = [_analyze_block(i, s, lexicon) for i, s in enumerate(samples)]
        lengths = tuple(b.length for b in blocks)
        max_len = max(lengths)
        width = max_len + rng.randint(0, 18)
        batch = pack_preferences(samples, lexicon, width, "<s>")
        assert batch.row_count == pack_blocks(lengths, width)[0]
        if n <= 10:
            assert batch.row_count == brute_force_min_bins(lengths, width)
        assert_full_invariants(batch, samples, lexicon)

    # Small widths must either pack or reject naming every oversize sample.
    for case in range(12):
        lexicon = trained_lexicon() if case % 2 else byte_lexicon()
        samples = [
            PreferenceSample(
                "".join(rng.choice("abc ") for _ in range(rng.randint(1, 12))),
                "".join(rng.choice("abc ") for _ in range(rng.randint(1, 6))),
                "".join(rng.choice("abc ") for _ in range(rng.randint(1, 6))),
            )
            for _ in range(rng.randint(1, 4))
        ]
        blocks = [_analyze_block(i, s, lexicon) for i, s in enumerate(samples)]
        lengths = tuple(b.length for b in blocks)
        width = rng.randint(1, max(lengths))
        oversize = [i for i, length in enumerate(lengths) if length > width]
        if oversize:
            try:
                pack_preferences(samples, lexicon, width, "<s>")
            except ValueError as exc:
                message = str(exc)
                for i in oversize:
                    assert f"sample {i}" in message
            else:
                raise AssertionError("expected oversize rejection")
        else:
            batch = pack_preferences(samples, lexicon, width, "<s>")
            assert_full_invariants(batch, samples, lexicon)


def _run_all():
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"\n{len(tests)} preference contract tests passed")


if __name__ == "__main__":
    _run_all()
