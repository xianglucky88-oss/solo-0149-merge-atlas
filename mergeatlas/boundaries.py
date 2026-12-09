from .normalize import require_mode


def utf8_boundary(raw, offset):
    return offset in (0, len(raw)) or (raw[offset] & 0xc0) != 0x80


def trim_boundary(spans, encoded, side, normalization):
    """Drop edge tokens until the kept encoded slice ends on UTF-8 boundaries.

    The retained tokens still carry their original-text provenance ranges, so
    trimming the encoded stream never loses the ability to trace back.
    """
    require_mode(normalization)
    if side == 'left':
        position = next((i for i, span in enumerate(spans)
                         if utf8_boundary(encoded, span.start)), len(spans))
        return spans[position:]
    end = next((i for i in range(len(spans), 0, -1)
                if utf8_boundary(encoded, spans[i - 1].end)), 0)
    return spans[:end]
