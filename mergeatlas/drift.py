from .encode import encode
from .ratio import footprint

def compare(texts, before, after):
    corpus = tuple(texts)
    old = footprint(corpus, before)
    new = footprint(corpus, after)
    changed = tuple(i for i, text in enumerate(corpus)
                    if encode(text, before) != encode(text, after))
    return old, new, changed
