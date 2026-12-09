from .lexicon import Lexicon
from .neighbors import frequencies
from .reserved import Reserved
from .rewrite import rewrite
from .selection import choose
from .word_table import word_table

def fit(entries, merges, *, markers=(), min_support=2, explicit=False):
    if type(merges) is not int or merges < 0 or type(min_support) is not int or min_support < 1:
        raise ValueError('invalid merge budget or support')
    reserved = Reserved(tuple(markers), explicit=explicit)
    table = word_table(entries, reserved)
    pairs = []
    first = Lexicon(reserved, ()).first_merge
    for token in range(first, first + merges):
        pair = choose(frequencies(table), min_support)
        if pair is None:
            break
        table = rewrite(table, pair, token)
        pairs.append(pair)
    return Lexicon(reserved, tuple(pairs))
