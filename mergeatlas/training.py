from .lexicon import Lexicon
from .neighbors import frequencies
from .normalize import RAW, require_mode
from .reserved import Reserved
from .rewrite import rewrite
from .selection import choose
from .word_table import word_table


def fit(entries, merges, *, markers=(), min_support=2, normalization=RAW):
    if type(merges) is not int or merges < 0 or type(min_support) is not int or min_support < 1:
        raise ValueError('invalid merge budget or support')
    require_mode(normalization)
    reserved = Reserved(tuple(markers))
    table = word_table(entries, reserved, normalization)
    pairs = []
    first = Lexicon(reserved, (), normalization).first_merge
    for token in range(first, first + merges):
        pair = choose(frequencies(table), min_support)
        if pair is None:
            break
        table = rewrite(table, pair, token)
        pairs.append(pair)
    return Lexicon(reserved, tuple(pairs), normalization)
