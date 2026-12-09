from .span import ranges_of


def byte_slice(text, span):
    """Source UTF-8 bytes backing a span, joining non-adjacent provenance ranges."""
    raw = text.encode('utf-8')
    data = bytearray()
    for start, end in ranges_of(span):
        if not 0 <= start <= end <= len(raw):
            raise ValueError('span outside text')
        data.extend(raw[start:end])
    return bytes(data)
