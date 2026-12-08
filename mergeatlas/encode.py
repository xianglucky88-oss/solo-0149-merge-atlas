from .ranked import apply_ranks
from .scan import pieces
from .span import Span

def encode(text, lexicon):
    position = 0
    output = []
    for run, protected in pieces(text, lexicon.reserved):
        raw = run.encode('utf-8')
        if protected:
            output.append(Span(lexicon.reserved.id_for(run), position, position + len(raw)))
        else:
            base = tuple(Span(byte, offset, offset + 1) for offset, byte in enumerate(raw, position))
            output.extend(apply_ranks(base, lexicon))
        position += len(raw)
    return tuple(output)
