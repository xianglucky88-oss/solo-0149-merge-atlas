def utf8_boundary(raw, offset):
    return offset in (0, len(raw)) or (raw[offset] & 0xc0) != 0x80

def trim_boundary(spans, raw, side):
    if side == 'left':
        position = next((i for i, span in enumerate(spans) if utf8_boundary(raw, span.start)), len(spans))
        return spans[position:]
    end = next((i for i in range(len(spans), 0, -1) if utf8_boundary(raw, spans[i-1].end)), 0)
    return spans[:end]
