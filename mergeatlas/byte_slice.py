def byte_slice(text, span):
    raw = text.encode('utf-8')
    if not 0 <= span.start <= span.end <= len(raw):
        raise ValueError('span outside text')
    return raw[span.start:span.end]
