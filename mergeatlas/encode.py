from .explicit import Control, ordinary_atoms, parse, source_ranges
from .ranked import apply_ranks
from .scan import pieces
from .span import Span

def encode(text, lexicon):
    if lexicon.reserved.explicit:
        return encode_marked(text, lexicon)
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

def encode_marked(text, lexicon):
    output = []
    for segment in parse(text, lexicon.reserved):
        if isinstance(segment, Control):
            output.append(Span(lexicon.reserved.id_for(segment.marker), segment.start, segment.end))
        else:
            for chunk in ordinary_atoms(segment.atoms):
                output.extend(encode_chunk(chunk, lexicon))
    return tuple(output)

def encode_chunk(atoms, lexicon):
    raw = b''.join(char.encode('utf-8') for char, _, _ in atoms)
    source = source_ranges(atoms)
    base = tuple(Span(byte, offset, offset + 1) for offset, byte in enumerate(raw))
    return tuple(Span(span.token, source[span.start][0], source[span.end - 1][1])
                 for span in apply_ranks(base, lexicon))
