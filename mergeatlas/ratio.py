from dataclasses import dataclass
from .encode import encode

@dataclass(frozen=True)
class Footprint:
    bytes: int
    tokens: int
    longest: int

def footprint(texts, lexicon):
    count = total = longest = 0
    for text in texts:
        length = len(encode(text, lexicon))
        count += len(text.encode('utf-8'))
        total += length
        longest = max(longest, length)
    return Footprint(count, total, longest)
