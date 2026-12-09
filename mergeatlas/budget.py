from .boundaries import trim_boundary
from .cut import cut
from .encode import encode
from .encoded import encoded_bytes


def budget(text, lexicon, width, side):
    spans = encode(text, lexicon)
    encoded = encoded_bytes(text, lexicon)
    kept = trim_boundary(cut(spans, width, side), encoded, side, lexicon.normalization)
    return kept, len(spans) - len(kept)
