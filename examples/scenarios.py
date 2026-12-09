from mergeatlas import CorpusEntry, decode, encode, fit, load, pack, save
from mergeatlas import (
    Annotation,
    Calibrator,
    calibrate as calibrate_annotations,
    calibrated_pack,
    candidate_distribution,
    sample_row,
)
from mergeatlas.byte_slice import byte_slice
from mergeatlas.drift import compare as compare_models
from mergeatlas.fingerprints import shared_ids
from mergeatlas.inspect import token_audit
from mergeatlas.lexicon import Lexicon, Reserved
from mergeatlas.span import Span
from mergeatlas.token_ids import actual_ids, ids_for


def train():
    model = fit([CorpusEntry('aaaa', 3)], 3)
    result = encode('aaaa', model)
    assert model.pairs == ((97, 97), (257, 257)) and ids_for(result) == (258,)
    return {'pairs': model.pairs, 'text': decode(ids_for(result), model)}


def weighted():
    corpus = [CorpusEntry('ab ab'), CorpusEntry('cd', 4)]
    model = fit(corpus, 1)
    assert model.pairs == ((99, 100),)
    return model.pairs


def tie():
    left = fit([CorpusEntry('fe ba')], 1, min_support=1)
    right = fit([CorpusEntry('ba fe')], 1, min_support=1)
    assert save(left) == save(right) and left.pairs == ((98, 97),)
    return left.pairs


def boundary():
    model = fit([CorpusEntry('aa bb', 4)], 5)
    pieces = token_audit(['aa bb'], model)
    assert [(item[1], item[2]) for item in pieces] == [(b' ', 1), (b'aa', 1), (b'bb', 1)]
    return [(token, raw.hex(), count) for token, raw, count in pieces]


def unicode():
    model = fit([CorpusEntry('湾湾', 3)], 4)
    text = '湾湾 🐋'
    spans = encode(text, model)
    assert b''.join(byte_slice(text, span) for span in spans) == text.encode('utf-8')
    assert decode(ids_for(spans), model) == text
    return {'spans': [span.__dict__ for span in spans], 'text': text}


def reserved():
    model = fit([CorpusEntry('<x><xy>湾', 2)], 2, markers=('<x', '<xy>'))
    spans = encode('<xy><x', model)
    assert ids_for(spans) == (258,257) and [(s.start,s.end) for s in spans] == [(0,4),(4,6)]
    return ids_for(spans)


def artifact():
    model = fit([CorpusEntry('abc', 5)], 5, markers=('[e]','[s]'))
    blob = save(model)
    assert load(blob) == model
    try:
        load(blob.replace(b'[e]',b'[z]'))
    except ValueError:
        return {'bytes': len(blob), 'tamper': 'rejected'}
    raise AssertionError('integrity check accepted modified bytes')


def truncate():
    model = fit([],0)
    keep = pack(['z🐋','🐋z'],model,2)
    last = pack(['🐋z'],model,2,truncate='left')[0]
    assert [decode(actual_ids(row),model) for row in (*keep,last)] == ['z','','z']
    return [row.__dict__ for row in (*keep,last)]


def batch():
    model = fit([CorpusEntry('ab',5)],2,markers=('[end]',))
    rows = pack(['ab[end]',''],model,3)
    assert rows[0].mask == (True,True,False) and rows[0].offsets == ((0,2),(2,7),None)
    assert rows[1].dropped == 0 and not any(rows[1].mask)
    return [row.__dict__ for row in rows]


def compare():
    before = fit([CorpusEntry('aa',3)],1)
    after = fit([CorpusEntry('bb',3)],1)
    old,new,changed = compare_models(['aa','bb','z'],before,after)
    assert changed == (0,1) and old.tokens == new.tokens == 4 and shared_ids(before,after) == ()
    return {'changed': changed, 'before': old.__dict__, 'after': new.__dict__}


def _distribution_payload(text, lexicon, width, calibration=None):
    return [
        {'ids': list(choice.ids), 'weight': choice.weight,
         'probability': round(choice.probability, 6),
         'boundaries': list(choice.candidate.piece_ends)}
        for choice in candidate_distribution(text, lexicon, width, calibration)
    ]


def calibrate():
    # A tiny vocabulary whose merge 257 covers 'ab'; the same text 'ab' has
    # two complete cuts inside width 2: the merged token and the byte pair.
    lex = fit([CorpusEntry('abab', 2)], 1)
    assert lex.pairs == ((97, 98),) and lex.first_merge == 257

    annotation = Annotation('ab', (97, 98), width=2, weight=10)
    calibration = calibrate_annotations([annotation], lex)
    ab_dist = _distribution_payload('ab', lex, 2, calibration)
    by_ids = {tuple(item['ids']): item for item in ab_dist}
    assert by_ids[(97, 98)]['weight'] == 11.0
    assert by_ids[(97, 98)]['probability'] == round(11 / 12, 6)
    assert by_ids[(257,)]['probability'] == round(1 / 12, 6)

    # Raising the relative annotation weight monotonically strengthens the
    # supported cut; every width-fitting cut keeps positive probability.
    curves = []
    for weight in (1, 10, 100):
        cal = calibrate_annotations([Annotation('ab', (97, 98), 2, weight)], lex)
        dist = candidate_distribution('ab', lex, 2, cal)
        p_split = next(c.probability for c in dist if c.ids == (97, 98))
        assert all(c.probability > 0 for c in dist)
        curves.append(round(p_split, 6))
    assert curves == sorted(curves) and len(set(curves)) == 3

    # Same annotation conditions, different relative weights: the heavier cut
    # is favored while the lighter cut still draws with positive probability.
    competing = calibrate_annotations([
        Annotation('ab', (257,), 2, 1),
        Annotation('ab', (97, 98), 2, 3),
    ], lex)
    comp = _distribution_payload('ab', lex, 2, competing)
    comp_by_ids = {tuple(item['ids']): item for item in comp}
    assert comp_by_ids[(97, 98)]['probability'] == round(2 / 3, 6)
    assert comp_by_ids[(257,)]['probability'] == round(1 / 3, 6)

    # The preference transfers to the same fragment inside an unannotated
    # text: 'abab' was never labeled, but each 'ab' byte-cut occurrence adds
    # the annotation weight.
    transfer = _distribution_payload('abab', lex, 4, calibration)
    transfer_by_ids = {tuple(item['ids']): item for item in transfer}
    assert transfer_by_ids[(97, 98, 97, 98)]['weight'] == 21.0
    assert transfer_by_ids[(257, 257)]['weight'] == 1.0

    # Seeded sampling over the unannotated batch observes every fitting cut
    # and the annotation-supported family dominates.
    import random
    rows = calibrated_pack(['abab'] * 3000, lex, 4, calibration=calibration,
                           rng=random.Random(20261209))
    counts = {}
    for row in rows:
        key = tuple(row.segmentation)
        counts[key] = counts.get(key, 0) + 1
    assert len(counts) == 4
    merged_only = counts[(257, 257)] / 3000

    def contains_byte_cut(cut):
        return any(cut[i:i + 2] == (97, 98) for i in range(len(cut) - 1))

    supported_family = sum(n for cut, n in counts.items() if contains_byte_cut(cut)) / 3000
    assert merged_only < 0.05 and supported_family > 0.95

    # Only one complete cut fits width 1 -> that cut is returned directly.
    unique = sample_row('ab', lex, 1)
    assert unique.source == 'unique' and unique.ids == (257,) and unique.probability == 1.0

    # A text that no complete cut can cover is reported, never truncated.
    too_long = sample_row('abc', lex, 1)
    assert too_long.ok is False and too_long.status == 'unbatchable'
    assert too_long.required == 2 and too_long.width == 1

    # Chinese bytes + reserved marker: sampled rows reconstruct exactly,
    # carry byte ranges and padding flags, and preserve piece/marker bounds.
    chinese = fit([CorpusEntry('海风 海风', 3)], 8, markers=('[END]',))
    cn_cal = calibrate_annotations([Annotation('海风', ('海', '风'), 4, 5)], chinese)
    cn_row = sample_row('海风[END]', chinese, 5, cn_cal, rng=random.Random(7))
    raw = '海风[END]'.encode('utf-8')
    assert len(cn_row.ids) == len(cn_row.mask) == len(cn_row.offsets) == 5
    rebuilt = b''.join(raw[start:end] for pair in cn_row.offsets if pair is not None
                       for start, end in (pair,))
    assert rebuilt == raw
    assert decode(actual_ids(cn_row), chinese) == '海风[END]'
    # The marker is always the atomic final source span at bytes (6, 11).
    marker_positions = [(token, pair) for token, pair, real in
                        zip(cn_row.ids, cn_row.offsets, cn_row.mask)
                        if real and token == 257]
    assert marker_positions == [(257, (6, 11))]
    assert all((token == 256) == (not real)
               for token, real in zip(cn_row.ids, cn_row.mask))
    assert all(pair is None for pair, real in zip(cn_row.offsets, cn_row.mask) if not real)
    assert byte_slice('海风[END]', Span(257, 6, 11)) == b'[END]'
    # A pinned view of the annotated 海|风|marker cut shows the exact layout.
    pinned = next(choice for choice in candidate_distribution(
        '海风[END]', chinese, 3, cn_cal) if choice.ids == (260, 261, 257))
    assert pinned.candidate.piece_ends == (2, 3)

    # The original deterministic tokenizer and packer are unchanged.
    deterministic = pack(['ab'], lex, 2)
    assert type(deterministic[0]).__name__ == 'Row'
    assert deterministic[0].ids == (257, 256)
    assert ids_for(encode('ab', lex)) == (257,)

    # The Calibrator facade lets the same calibration serve later texts.
    batcher = Calibrator(lex, [Annotation('ab', (97, 98), 2, 10)],
                         rng=random.Random(11))
    later = batcher.pack(['ab', 'abab'], 4)
    assert all(row.ok and decode(actual_ids(row), lex) in ('ab', 'abab')
               for row in later)

    return {
        'ab_distribution': ab_dist,
        'weight_curve_split_probability': curves,
        'competing': comp,
        'transfer_abab': transfer,
        'seeded_counts': {str(list(cut)): count for cut, count in sorted(counts.items())},
        'unique_width1': list(unique.ids),
        'unbatchable': {'text': too_long.text, 'width': too_long.width,
                        'required': too_long.required},
        'chinese_row': {'ids': list(cn_row.ids), 'mask': list(cn_row.mask),
                         'offsets': [list(pair) if pair else None for pair in cn_row.offsets],
                         'boundaries': list(cn_row.boundaries),
                         'source': cn_row.source},
        'deterministic_pack_ids': list(deterministic[0].ids),
    }
