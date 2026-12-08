from .boundaries import trim_boundary
from .cut import cut
from .encode import encode

def budget(text, lexicon, width, side):
    spans = encode(text, lexicon)
    kept = trim_boundary(cut(spans, width, side), text.encode('utf-8'), side)
    return kept, len(spans) - len(kept)
