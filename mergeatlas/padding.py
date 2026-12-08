from .lexicon import PAD
from .row import Row
from .token_ids import ids_for

def pad(kept, width, dropped):
    pads = width - len(kept)
    if pads < 0:
        raise ValueError('row exceeds width')
    return Row(ids_for(kept) + (PAD,) * pads, (True,) * len(kept) + (False,) * pads,
               tuple((span.start, span.end) for span in kept) + (None,) * pads, dropped)
