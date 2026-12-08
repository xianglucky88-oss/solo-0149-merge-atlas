from collections import Counter
from .encode import encode

def usage(texts, lexicon):
    counts = Counter(span.token for text in texts for span in encode(text, lexicon))
    return tuple(sorted(counts.items()))
