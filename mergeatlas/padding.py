from .lexicon import PAD
from .row import Row
from .span import ranges_of
from .token_ids import ids_for


def _offset(span):
    ranges = ranges_of(span)
    if len(ranges) == 1:
        return ranges[0]
    return ranges


def pad(kept, width, dropped):
    pads = width - len(kept)
    if pads < 0:
        raise ValueError('row exceeds width')
    return Row(ids_for(kept) + (PAD,) * pads,
               (True,) * len(kept) + (False,) * pads,
               tuple(_offset(span) for span in kept) + (None,) * pads,
               dropped)
