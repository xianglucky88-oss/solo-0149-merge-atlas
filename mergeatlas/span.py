from dataclasses import dataclass


@dataclass(frozen=True)
class Span:
    """A token positioned inside the encoded byte stream.

    ``start``/``end`` bound the encoded bytes the token occupies.  ``ranges``
    holds the actual source UTF-8 byte ranges the token contributes; for raw
    encoding it is always the single range ``(start, end)``, while NFC encoding
    can yield several non-adjacent or reordered ranges.
    """

    token: int
    start: int
    end: int
    ranges: tuple[tuple[int, int], ...] = ()

    def __post_init__(self):
        if not self.ranges:
            object.__setattr__(self, 'ranges', ((self.start, self.end),))

    def join(self, right, token):
        if self.end != right.start:
            raise ValueError('merges require contiguous bytes')
        return Span(token, self.start, right.end,
                    _coalesce(self.ranges + right.ranges))


def _coalesce(ranges):
    merged = []
    for start, end in ranges:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return tuple(merged)


def ranges_of(span):
    """Source byte ranges in contribution order, coalesced where they touch."""
    return _coalesce(span.ranges)
