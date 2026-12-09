from mergeatlas import CorpusEntry, decode, encode, fit, load, pack, save
from mergeatlas.byte_slice import byte_slice
from mergeatlas.drift import compare as compare_models
from mergeatlas.fingerprints import shared_ids
from mergeatlas.inspect import token_audit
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


def marked():
    model = fit([CorpusEntry('海风 ⟦[END]⟧',3),CorpusEntry('海风 [END]',2)],6,
                markers=('[END]','<x','<xy>'),explicit=True)
    text = '海风 ⟦<xy>⟧⟦<x⟧ 引用 [END] 与 \\\\ \\⟦'
    spans = encode(text,model)
    ids = ids_for(spans)
    assert 258 in ids and 259 in ids and 257 not in ids
    assert b''.join(byte_slice(text,span) for span in spans) == text.encode('utf-8')
    assert ids_for(encode('⟦<x<xy>⟧',model)) == (258,259)
    rendered = decode(ids,model)
    assert rendered == text and ids_for(encode(rendered,model)) == ids
    assert load(save(model)) == model
    assert pack(['⟦[END]⟧'],model,4)[0].offsets[0] == (0,11)
    for bad in ('⟦[END]','⟦⟧','⟦[END] x⟧','⟧','trail \\'):
        try:
            encode(bad,model)
        except ValueError:
            continue
        raise AssertionError(f'accepted invalid marked text: {bad!r}')
    classic = fit([CorpusEntry('海风 [END]',2)],6,markers=('[END]',))
    assert 257 in ids_for(encode('海风 [END]',classic))
    return {'ids': ids, 'offsets': [(span.start,span.end) for span in spans],
            'rendered': rendered}
