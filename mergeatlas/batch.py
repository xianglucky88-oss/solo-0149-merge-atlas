from .budget import budget
from .padding import pad

def pack(texts, lexicon, width, *, truncate='right'):
    if type(width) is not int or width < 0 or truncate not in ('left', 'right'):
        raise ValueError('invalid batch budget')
    rows = []
    for text in texts:
        kept, dropped = budget(text, lexicon, width, truncate)
        rows.append(pad(kept, width, dropped))
    return tuple(rows)
