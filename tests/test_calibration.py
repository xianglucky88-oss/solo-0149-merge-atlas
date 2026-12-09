"""Tests for annotation-calibrated segmentation and fixed-width batching.

Runs under pytest (functions named ``test_*``, plain asserts) and also
standalone: ``python3 -B tests/test_calibration.py``.
"""

import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mergeatlas import (  # noqa: E402
    Annotation,
    Calibration,
    CalibratedRow,
    Calibrator,
    CorpusEntry,
    UnbatchableRow,
    calibrate,
    calibrated_pack,
    candidate_distribution,
    decode,
    enumerate_candidates,
    fit,
    pack,
    sample_row,
)
from mergeatlas.byte_slice import byte_slice  # noqa: E402
from mergeatlas.lexicon import Lexicon, Reserved  # noqa: E402
from mergeatlas.token_ids import actual_ids, ids_for  # noqa: E402


def ascii_lex():
    # id 257 == merge of bytes (97, 98) -> surface b'ab'
    return Lexicon(Reserved(()), ((97, 98),))


def aaa_lex():
    # 257 = aa, 258 = aaa (merge of 257 with byte a)
    return Lexicon(Reserved(()), ((97, 97), (257, 97)))


def chinese_lex():
    return fit([CorpusEntry('海风 海风', 3)], 8, markers=('[END]',))


def reconstructs(row, text, lex):
    raw = text.encode('utf-8')
    covered = b''.join(raw[start:end] for pair in row.offsets if pair is not None
                       for start, end in (pair,))
    return covered == raw and decode(actual_ids(row), lex) == text


# ---------------------------------------------------------------------------
# Candidate enumeration
# ---------------------------------------------------------------------------

def test_enumerate_all_complete_cuts_ascii():
    lex = ascii_lex()
    cuts = [c.ids for c in enumerate_candidates('ab', lex, 2)]
    assert cuts == [(97, 98), (257,)]
    cuts3 = [c.ids for c in enumerate_candidates('abc', lex, 3)]
    assert cuts3 == [(97, 98, 99), (257, 99)]
    # width 2 excludes the three-byte cut of abc
    assert [c.ids for c in enumerate_candidates('abc', lex, 2)] == [(257, 99)]


def test_enumerate_lattice_aaa():
    lex = aaa_lex()
    cuts = [c.ids for c in enumerate_candidates('aaa', lex, 3)]
    assert cuts == [(97, 97, 97), (97, 257), (257, 97), (258,)]
    assert [c.ids for c in enumerate_candidates('aaa', lex, 1)] == [(258,)]
    assert [c.ids for c in enumerate_candidates('aaa', lex, 2)] == [
        (97, 257), (257, 97), (258,)]


def test_candidate_spans_are_contiguous_byte_ranges():
    lex = chinese_lex()
    for candidate in enumerate_candidates('海风[END]', lex, 6):
        raw = '海风[END]'.encode('utf-8')
        joined = b''
        for span in candidate.spans:
            assert span.start >= 0 and span.end <= len(raw)
            joined += raw[span.start:span.end]
            assert span.end > span.start
        assert joined == raw
        # adjacent spans tile without gaps
        for left, right in zip(candidate.spans, candidate.spans[1:]):
            assert left.end == right.start


def test_piece_boundaries_and_marker_atomicity():
    lex = chinese_lex()
    candidates = enumerate_candidates('海风[END]', lex, 4)
    # every candidate keeps the marker as the final atomic id 257
    for candidate in candidates:
        assert candidate.ids[-1] == 257
        last_span = candidate.spans[-1]
        assert (last_span.token, last_span.start, last_span.end) == (257, 6, 11)
        assert candidate.piece_ends[-1] == len(candidate.ids)
        # boundary between the ordinary run and the marker
        assert candidate.piece_ends[0] == len(candidate.ids) - 1
    # spaces stay independent pieces: '海 风' yields three pieces
    space_candidates = enumerate_candidates('海 风', lex, 5)
    assert space_candidates
    for candidate in space_candidates:
        assert 32 in candidate.ids
        space_index = candidate.ids.index(32)
        # piece ends: after the 海 tokens, after the standalone space token,
        # and after the final 风 tokens.
        assert candidate.piece_ends == (
            space_index, space_index + 1, len(candidate.ids))


def test_marker_longest_match_wins():
    lex = Lexicon(Reserved(('<x', '<xy>')), ())
    candidates = enumerate_candidates('<xy><x', lex, 4)
    assert [c.ids for c in candidates] == [(258, 257)]
    spans = candidates[0].spans
    assert [(s.token, s.start, s.end) for s in spans] == [(258, 0, 4), (257, 4, 6)]


def test_empty_text_and_zero_width():
    lex = ascii_lex()
    only = enumerate_candidates('', lex, 0)
    assert len(only) == 1 and only[0].ids == ()
    row = sample_row('', lex, 0)
    assert isinstance(row, CalibratedRow)
    assert row.ids == () and row.mask == () and row.offsets == ()
    row_w = sample_row('', lex, 3)
    assert row_w.ids == (256, 256, 256)
    assert row_w.mask == (False, False, False)
    assert row_w.offsets == (None, None, None)


def test_invalid_width_rejected():
    lex = ascii_lex()
    for bad in (-1, 1.5, '2', True):
        try:
            enumerate_candidates('ab', lex, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f'accepted bad width {bad!r}')


# ---------------------------------------------------------------------------
# Annotation validation and calibration
# ---------------------------------------------------------------------------

def test_annotation_record_validation():
    Annotation('ab', (97, 98), 2, 1)
    Annotation('ab', ('a', 'b'), 2, 1.5)
    Annotation('ab', (97, 98), 0, 1)
    invalid_calls = [
        lambda: Annotation('ab', (97, 98), -1, 1),
        lambda: Annotation('ab', (97, 98), 1.0, 1),
        lambda: Annotation('ab', (97, 98), True, 1),
        lambda: Annotation('ab', (97, 98), 2, 0),
        lambda: Annotation('ab', (97, 98), 2, -1.0),
        lambda: Annotation('ab', (97, 98), 2, float('nan')),
        lambda: Annotation('ab', (97, 98), 2, True),
        lambda: Annotation('ab', (97, 98), 2, 'x'),
        lambda: Annotation(123, (97, 98), 2, 1),
        lambda: Annotation('ab', [('a',)], 2, 1),
    ]
    for call in invalid_calls:
        try:
            call()
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f'accepted invalid annotation call {call}')


def test_calibration_rejects_incompatible_annotation():
    lex = ascii_lex()
    bad = [
        Annotation('ab', (999,), 2, 1),          # unknown id
        Annotation('ab', (97,), 2, 1),            # does not reconstruct
        Annotation('ab', (97, 98, 99), 2, 2),     # cut too long for width
        Annotation('abc', (257,), 2, 1),          # merge covers only 'ab'
    ]
    for ann in bad:
        try:
            calibrate([ann], lex)
        except ValueError:
            pass
        else:
            raise AssertionError(f'calibration accepted {ann}')


def test_string_surface_resolution_and_ambiguity():
    lex = chinese_lex()
    cal = calibrate([Annotation('海风', ('海', '风'), 4, 2)], lex)
    assert cal.patterns[0].ids == (260, 261)
    assert cal.patterns[0].fragment == '海风'.encode('utf-8')
    # compact tuple form
    cal2 = calibrate([('ab', (97, 98), 2, 3)], ascii_lex())
    assert cal2.patterns[0].weight == 3.0


def test_calibration_binds_lexicon():
    cal = calibrate([Annotation('ab', (97, 98), 2, 1)], ascii_lex())
    other = aaa_lex()
    try:
        calibrated_pack(['ab'], other, 2, calibration=cal)
    except ValueError:
        pass
    else:
        raise AssertionError('calibration accepted for a different lexicon')


# ---------------------------------------------------------------------------
# Exact weight / probability semantics
# ---------------------------------------------------------------------------

def test_direct_annotation_tilts_exact_distribution():
    lex = ascii_lex()
    cal = calibrate([Annotation('ab', (97, 98), 2, 10)], lex)
    dist = candidate_distribution('ab', lex, 2, cal)
    by_ids = {ch.ids: ch for ch in dist}
    assert by_ids[(97, 98)].weight == 11.0
    assert by_ids[(257,)].weight == 1.0
    assert abs(by_ids[(97, 98)].probability - 11 / 12) < 1e-12
    assert abs(by_ids[(257,)].probability - 1 / 12) < 1e-12


def test_higher_weight_monotonically_increases_preference():
    lex = ascii_lex()
    probs = []
    for weight in (1, 2, 10, 100):
        cal = calibrate([Annotation('ab', (97, 98), 2, weight)], lex)
        dist = candidate_distribution('ab', lex, 2, cal)
        probs.append(next(ch.probability for ch in dist if ch.ids == (97, 98)))
    assert probs == sorted(probs) and len(set(probs)) == 4
    # Exact formula p = (w + 1) / (w + 2) for the two-candidate case.
    for weight, prob in zip((1, 2, 10, 100), probs):
        assert abs(prob - (weight + 1) / (weight + 2)) < 1e-12


def test_equal_conditions_higher_weight_wins_but_other_survives():
    lex = ascii_lex()
    cal = calibrate([
        Annotation('ab', (257,), 2, 1),
        Annotation('ab', (97, 98), 2, 3),
    ], lex)
    dist = candidate_distribution('ab', lex, 2, cal)
    by_ids = {ch.ids: ch for ch in dist}
    assert by_ids[(97, 98)].weight == 4.0   # base 1 + annotation 3
    assert by_ids[(257,)].weight == 2.0     # base 1 + annotation 1
    assert by_ids[(97, 98)].probability == 2 / 3
    assert by_ids[(257,)].probability == 1 / 3
    # Both cuts remain strictly possible.
    assert all(ch.probability > 0 for ch in dist)


def test_unannotated_candidates_keep_base_weight():
    lex = aaa_lex()
    cal = calibrate([Annotation('aaa', (97, 97, 97), 3, 5)], lex)
    dist = candidate_distribution('aaa', lex, 3, cal)
    weights = {ch.ids: ch.weight for ch in dist}
    assert weights == {(97, 97, 97): 6.0, (97, 257): 1.0,
                       (257, 97): 1.0, (258,): 1.0}
    assert all(ch.probability > 0 for ch in dist)


def test_fragment_preference_transfers_to_unannotated_text():
    lex = ascii_lex()
    cal = calibrate([Annotation('ab', (97, 98), 2, 10)], lex)
    # 'abab' was never annotated; the 'ab' fragment pattern still applies.
    dist = candidate_distribution('abab', lex, 4, cal)
    weights = {ch.ids: ch.weight for ch in dist}
    assert weights == {
        (97, 98, 97, 98): 21.0,   # pattern occurs twice
        (97, 98, 257): 11.0,      # one occurrence
        (257, 97, 98): 11.0,      # one occurrence
        (257, 257): 1.0,          # zero occurrences
    }
    total = sum(weights.values())

    def has_byte_cut(ids):
        return any(ids[i:i + 2] == (97, 98) for i in range(len(ids) - 1))

    preferred_family = sum(w for ids, w in weights.items() if has_byte_cut(ids))
    assert preferred_family / total > 0.95
    # A text sharing the fragment inside a larger context also inherits it.
    dist2 = candidate_distribution('abz', Lexicon(Reserved(()), ((97, 98),)), 3, cal)
    # 'abz' candidates: (97,98,122) and (257,122); only the byte cut matches.
    w2 = {ch.ids: ch.weight for ch in dist2}
    assert w2[(97, 98, 122)] == 11.0
    assert w2[(257, 122)] == 1.0


def test_transfer_respects_exact_fragment_segmentation():
    # Annotation supports the merged 'ab' cut; the byte split must NOT inherit
    # that preference merely because the same characters appear.
    lex = ascii_lex()
    cal = calibrate([Annotation('ab', (257,), 2, 4)], lex)
    dist = candidate_distribution('ab', lex, 2, cal)
    weights = {ch.ids: ch.weight for ch in dist}
    assert weights[(257,)] == 5.0
    assert weights[(97, 98)] == 1.0


# ---------------------------------------------------------------------------
# Sampling behavior
# ---------------------------------------------------------------------------

def test_seeded_sampling_matches_distribution_and_covers_all_cuts():
    lex = aaa_lex()
    cal = calibrate([Annotation('aaa', (97, 97, 97), 3, 5)], lex)
    texts = ['aaa'] * 6000
    rows = calibrated_pack(texts, lex, 3, calibration=cal,
                           rng=random.Random(20261209))
    counts = Counter(r.segmentation for r in rows)
    assert len(counts) == 4
    freq = {ids: count / 6000 for ids, count in counts.items()}
    expected = {(97, 97, 97): 2 / 3, (97, 257): 1 / 9,
                (257, 97): 1 / 9, (258,): 1 / 9}
    for ids, p in expected.items():
        assert abs(freq[ids] - p) < 0.03, (ids, freq[ids], p)
    # Every row is a complete, padded, reconstructing row.
    for row in rows:
        assert isinstance(row, CalibratedRow) and row.ok
        assert row.ids[len(row.segmentation):] == (256,) * (3 - len(row.segmentation))
        assert reconstructs(row, 'aaa', lex)


def test_higher_weight_changes_seeded_frequency_monotonically():
    lex = ascii_lex()
    frequencies = []
    for weight in (1, 100):
        rows = calibrated_pack(['ab'] * 4000, lex, 2,
                               [Annotation('ab', (97, 98), 2, weight)],
                               rng=random.Random(1234 + weight))
        frequencies.append(sum(r.segmentation == (97, 98) for r in rows) / 4000)
    assert frequencies[1] > frequencies[0]


def test_unique_candidate_is_returned_deterministically():
    lex = aaa_lex()
    for seed in range(5):
        row = sample_row('aaa', lex, 1, rng=random.Random(seed))
        assert row.source == 'unique'
        assert row.ids == (258,)
        assert row.probability == 1.0
        assert row.candidates == 1
        assert reconstructs(row, 'aaa', lex)


def test_default_calibration_is_uniform_and_still_samples():
    lex = aaa_lex()
    rows = calibrated_pack(['aaa'] * 2000, lex, 3, rng=random.Random(7))
    counts = Counter(r.segmentation for r in rows)
    assert len(counts) == 4
    for ids, count in counts.items():
        assert 0.15 < count / 2000 < 0.35


# ---------------------------------------------------------------------------
# Rows: reconstruction, offsets, mask, boundaries
# ---------------------------------------------------------------------------

def test_row_layout_chinese_marker_unicode():
    lex = chinese_lex()
    cal = calibrate([Annotation('海风', (260, 261), 4, 5)], lex)
    row = sample_row('海风[END]', lex, 5, cal, rng=random.Random(3))
    assert isinstance(row, CalibratedRow)
    assert row.width == 5 and len(row.ids) == 5
    assert len(row.mask) == 5 and len(row.offsets) == 5
    assert row.mask.count(False) == 5 - len(row.segmentation)
    assert row.offsets[-1] is None if not row.mask[-1] else True
    assert reconstructs(row, '海风[END]', lex)
    # Offsets map each real token to the exact source byte range.
    text = '海风[END]'
    for token, pair, real in zip(row.ids, row.offsets, row.mask):
        if real:
            assert pair is not None
            start, end = pair
            fake_span = type('S', (), {'start': start, 'end': end})()
            assert byte_slice(text, fake_span) == text.encode('utf-8')[start:end]
            assert token in range(0, lex.first_merge + len(lex.pairs))
        else:
            assert token == 256 and pair is None


def test_row_without_padding_has_full_mask():
    lex = ascii_lex()
    # Width 1 admits only the merged cut, whose single token fills the row.
    row = sample_row('ab', lex, 1)
    assert row.source == 'unique'
    assert row.ids == (257,)
    assert row.mask == (True,)
    assert row.offsets == ((0, 2),)
    assert row.dropped == 0
    # At a wider width every cut leaves padding slots with None offsets.
    wide = sample_row('ab', lex, 3, rng=random.Random(0))
    assert len(wide.ids) == len(wide.mask) == len(wide.offsets) == 3
    assert any(not flag for flag in wide.mask)
    for pair, flag in zip(wide.offsets, wide.mask):
        assert (pair is None) == (not flag)


def test_calibrator_facade_reuses_calibration_and_stream():
    lex = ascii_lex()
    batcher = Calibrator(lex, [Annotation('ab', (97, 98), 2, 10)],
                         rng=random.Random(99))
    rows = batcher.pack(['ab', 'abab'], 4)
    assert len(rows) == 2
    assert all(r.ok for r in rows)
    dist = batcher.distribution('ab', 2)
    assert len(dist) == 2


# ---------------------------------------------------------------------------
# Unbatchable texts
# ---------------------------------------------------------------------------

def test_unbatchable_text_is_reported_not_truncated():
    lex = ascii_lex()  # only ab merge; 'abc' needs >= 2 tokens, 'abcd' >= 2
    outcome = sample_row('abc', lex, 1)
    assert isinstance(outcome, UnbatchableRow)
    assert outcome.ok is False and outcome.status == 'unbatchable'
    assert outcome.reason == 'width_too_small'
    assert outcome.width == 1 and outcome.required == 2
    assert outcome.ids == () and outcome.mask == () and outcome.offsets == ()
    # The original text is untouched: no row was produced that could be decoded.
    batch = calibrated_pack(['abc', 'ab'], lex, 1,
                             [Annotation('ab', (257,), 1, 1)], seed=1)
    assert isinstance(batch[0], UnbatchableRow)
    assert isinstance(batch[1], CalibratedRow)
    assert batch[1].ids == (257,) and batch[1].source == 'unique'


def test_unbatchable_raise_mode():
    from mergeatlas import BatchTooLongError
    lex = ascii_lex()
    try:
        sample_row('abc', lex, 1, on_unbatchable='raise')
    except BatchTooLongError as exc:
        assert exc.outcome.required == 2
    else:
        raise AssertionError('expected BatchTooLongError')


def test_invalid_on_unbatchable_value():
    try:
        sample_row('ab', ascii_lex(), 2, on_unbatchable='truncate')
    except ValueError:
        pass
    else:
        raise AssertionError('accepted invalid on_unbatchable')


# ---------------------------------------------------------------------------
# Backward compatibility: deterministic encode/pack unchanged
# ---------------------------------------------------------------------------

def test_original_deterministic_pack_unchanged():
    model = fit([CorpusEntry('ab', 5)], 2, markers=('[end]',))
    rows = pack(['ab[end]', ''], model, 3)
    assert rows[0].mask == (True, True, False)
    assert rows[0].offsets == ((0, 2), (2, 7), None)
    assert rows[0].ids == (258, 257, 256)
    assert rows[1].dropped == 0 and not any(rows[1].mask)
    # Repeated deterministic calls give the identical cut.
    again = pack(['ab[end]'], model, 3)
    assert again[0].ids == rows[0].ids and again[0].offsets == rows[0].offsets
    # Truncation still works exactly as before.
    keep = pack(['z🐋', '🐋z'], model, 2)
    last = pack(['🐋z'], model, 2, truncate='left')[0]
    assert [decode(actual_ids(row), model) for row in (*keep, last)] == ['z', '', 'z']


def test_pack_delegates_to_calibrated_when_annotations_given():
    lex = ascii_lex()
    ann = [Annotation('ab', (97, 98), 2, 10)]
    row = pack(['ab'], lex, 2, annotations=ann, rng=random.Random(0))[0]
    assert isinstance(row, CalibratedRow)
    assert row.probability > 0 and row.candidates == 2


def test_pack_without_annotations_stays_deterministic_row_type():
    from mergeatlas.row import Row
    lex = ascii_lex()
    row = pack(['ab'], lex, 2)[0]
    assert type(row) is Row
    assert row.ids == (257, 256)


# ---------------------------------------------------------------------------
# Example scenarios keep working
# ---------------------------------------------------------------------------

def test_all_example_scenarios_pass():
    from examples import scenarios
    for name in ('train', 'weighted', 'tie', 'boundary', 'unicode', 'reserved',
                 'artifact', 'truncate', 'batch', 'compare', 'calibrate'):
        result = getattr(scenarios, name)()
        assert result is not None, name


def _run_all():
    tests = [(name, obj) for name, obj in sorted(globals().items())
             if name.startswith('test_') and callable(obj)]
    passed = 0
    for name, fn in tests:
        fn()
        passed += 1
        print(f'PASS {name}')
    print(f'\n{passed} tests passed')


if __name__ == '__main__':
    _run_all()
