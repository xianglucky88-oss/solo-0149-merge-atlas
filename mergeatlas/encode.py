from .normalize import encode_provenance
from .ranked import apply_ranks
from .scan import pieces
from .span import Span


def encode(text, lexicon):
    output = []
    encoded_position = 0
    source_position = 0
    for run, protected in pieces(text, lexicon.reserved):
        raw = run.encode('utf-8')
        if protected:
            output.append(Span(lexicon.reserved.id_for(run),
                               encoded_position, encoded_position + len(raw),
                               ((source_position, source_position + len(raw)),)))
            encoded_position += len(raw)
            source_position += len(raw)
            continue
        encoded, provenance = encode_provenance(run, lexicon.normalization)
        base = tuple(
            Span(value, encoded_position + offset, encoded_position + offset + 1,
                 tuple(_global_range(source_position, source) for source in group))
            for offset, (value, group) in enumerate(zip(encoded, provenance))
        )
        output.extend(apply_ranks(base, lexicon))
        encoded_position += len(encoded)
        source_position += len(raw)
    return tuple(output)


def _global_range(base, source_offset):
    start = base + source_offset
    return start, start + 1
