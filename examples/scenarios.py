from mergeatlas import (
    CorpusEntry,
    PreferenceSample,
    decode,
    encode,
    fit,
    load,
    pack,
    pack_preferences,
    save,
)
from mergeatlas.byte_slice import byte_slice
from mergeatlas.drift import compare as compare_models
from mergeatlas.fingerprints import shared_ids
from mergeatlas.inspect import token_audit
from mergeatlas.token_ids import actual_ids, ids_for
from mergeatlas.preference import visible_positions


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


def preference():
    # Byte-level lexicon with the trainer start marker: each byte is one token,
    # so a sample block length is exactly 1 + prompt bytes + answer bytes.
    model = fit([], 0, markers=('<s>',))

    # One sample: the identical prompt prefix is stored once; the two answers
    # get independent branches, numbering, visibility and score attribution.
    shared = PreferenceSample('ab', 'cd', 'ce', sample_id='shared')
    batch = pack_preferences([shared], model, 16, '<s>')
    row = batch.rows[0]
    assert batch.row_count == 1 and batch.block_lengths == (7,)
    assert row.ids[:7] == (257, 97, 98, 99, 100, 99, 101)
    assert [slot.logical_position for slot in row.slots[:7]] == [0, 1, 2, 3, 4, 3, 4]
    assert set(visible_positions(row, 6)) == {0, 1, 2, 5, 6}
    assert [(t.position, t.answer, t.byte_start, t.byte_end) for t in row.score_targets] == [
        (3, 0, 0, 1), (4, 0, 1, 2), (5, 1, 0, 1), (6, 1, 1, 2),
    ]
    assert [decode(route.content_ids, model) for route in batch.routes] == ['abcd', 'abce']

    # A merge crossing the prompt/answer boundary belongs to answer scoring;
    # its byte range is clipped to the answer-side bytes only.
    merged = fit([CorpusEntry('aa bb', 4), CorpusEntry('ab', 3)], 4, markers=('<s>',))
    cross = PreferenceSample('a', 'a bb', 'x bb', sample_id='cross')
    cross_batch = pack_preferences([cross], merged, 12, '<s>')
    cross_row = cross_batch.rows[0]
    crossing = next(t for t in cross_row.score_targets if t.crosses_boundary)
    assert crossing.answer == 0 and (crossing.byte_start, crossing.byte_end) == (0, 1)
    assert decode((crossing.token,), merged) == 'aa'

    # Blocks of lengths (6,6,5,5,4,4) in width 10 need exactly 3 rows; the
    # exact solver finds the optimum (first-fit-decreasing alone yields 4).
    packed = [
        PreferenceSample('a', 'bc', 'de'),
        PreferenceSample('a', 'bc', 'de'),
        PreferenceSample('a', 'b', 'cd'),
        PreferenceSample('a', 'b', 'cd'),
        PreferenceSample('a', 'b', 'c'),
        PreferenceSample('a', 'b', 'c'),
    ]
    multi = pack_preferences(packed, model, 10, 257)
    assert multi.row_count == 3
    assert multi.placement == ((0, 4), (1, 5), (2, 3))
    assert all(sum(multi.block_lengths[i] for i in plan) == 10 for plan in multi.placement)

    # A sample that cannot fit one row names the sample and rejects the batch.
    rejection = None
    try:
        pack_preferences(
            [shared, PreferenceSample('x' * 30, 'y', 'z', sample_id='huge')],
            model, 10, '<s>',
        )
    except ValueError as exc:
        rejection = str(exc)
    assert rejection is not None and "huge" in rejection and "needs 33 positions" in rejection

    return {
        'shared_layout': {
            'ids': list(row.ids),
            'mask': list(row.mask),
            'kinds': [slot.kind for slot in row.slots],
            'logical_positions': [slot.logical_position for slot in row.slots],
            'visible': [[list(interval) for interval in slot.visible] for slot in row.slots],
            'targets': [target.__dict__ for target in row.score_targets],
            'routes': [
                {
                    'answer': route.answer,
                    'logical_ids': list(route.logical_ids),
                    'logical_to_physical': list(route.logical_to_physical),
                }
                for route in batch.routes
            ],
        },
        'cross_boundary': {
            'ids': list(cross_row.ids[:8]),
            'cross_target': crossing.__dict__,
            'cross_token_text': decode((crossing.token,), merged),
        },
        'multi_row': {
            'width': multi.width,
            'row_count': multi.row_count,
            'block_lengths': list(multi.block_lengths),
            'placement': [list(plan) for plan in multi.placement],
        },
        'rejection': rejection,
    }
