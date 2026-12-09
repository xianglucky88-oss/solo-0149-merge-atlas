from mergeatlas import CorpusEntry, NFC, decode, encode, fit, load, pack, save
from mergeatlas.byte_slice import byte_slice
from mergeatlas.drift import compare as compare_models
from mergeatlas.fingerprints import shared_ids
from mergeatlas.inspect import token_audit
from mergeatlas.span import ranges_of
from mergeatlas.token_ids import actual_ids, ids_for
import unicodedata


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


def nfc_unify():
    decomposed = 'e' + '́'
    composed = 'é'
    model = fit([CorpusEntry(decomposed, 4), CorpusEntry(composed, 4)], 2,
                normalization=NFC)
    split_ids = ids_for(encode(decomposed, model))
    joined_ids = ids_for(encode(composed, model))
    assert split_ids == joined_ids
    assert decode(joined_ids, model) == composed
    restored = load(save(model))
    assert encode(decomposed, restored) == encode(decomposed, model)
    return {'ids': joined_ids, 'decoded': decode(joined_ids, model)}


def nfc_trace():
    reordered = 'a' + '̀' + '̧'
    model = fit([CorpusEntry(reordered, 5),
                 CorpusEntry('ab', 5)], 3, normalization=NFC, min_support=1)
    spans = encode(reordered, model)
    covered = sorted({offset for span in spans
                      for start, end in ranges_of(span)
                      for offset in range(start, end)})
    assert covered == list(range(len(reordered.encode('utf-8'))))
    assert b''.join(byte_slice(reordered, span) for span in spans) == reordered.encode('utf-8')
    rows = pack([reordered], model, 2, truncate='right')
    kept = actual_ids(rows[0])
    assert decode(kept, model) == unicodedata.normalize('NFC', reordered)
    narrow = pack([reordered], model, 1, truncate='right')[0]
    decode(actual_ids(narrow), model)
    return {'spans': [{'token': span.token, 'ranges': ranges_of(span)} for span in spans],
            'packed': rows[0].__dict__,
            'narrow': narrow.__dict__}
