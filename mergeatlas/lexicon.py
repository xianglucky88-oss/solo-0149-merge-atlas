from dataclasses import dataclass
from .normalize import RAW, require_mode
from .reserved import Reserved

PAD = 256


@dataclass(frozen=True)
class Lexicon:
    reserved: Reserved
    pairs: tuple[tuple[int, int], ...]
    normalization: str = RAW

    def __post_init__(self):
        pairs = tuple(tuple(pair) for pair in self.pairs)
        object.__setattr__(self, 'pairs', pairs)
        object.__setattr__(self, 'normalization', require_mode(self.normalization))
        seen = set()
        for token, pair in enumerate(pairs, self.first_merge):
            if len(pair) != 2 or any(type(part) is not int or part < 0 or part >= token or
                                     PAD <= part < self.first_merge for part in pair):
                raise ValueError('invalid merge parents')
            if pair in seen:
                raise ValueError('duplicate merge')
            seen.add(pair)

    @property
    def first_merge(self):
        return 257 + len(self.reserved.texts)
