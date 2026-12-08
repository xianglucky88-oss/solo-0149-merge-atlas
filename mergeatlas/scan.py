from .chunks import ordinary

def pieces(text, reserved):
    if not isinstance(text, str):
        raise TypeError('text must be a string')
    markers = sorted(reserved.texts, key=lambda item: (-len(item), item))
    position = pending = 0
    while position < len(text):
        marker = next((item for item in markers if text.startswith(item, position)), None)
        if marker is None:
            position += 1
            continue
        yield from ((run, False) for run in ordinary(text[pending:position]))
        yield marker, True
        position += len(marker)
        pending = position
    yield from ((run, False) for run in ordinary(text[pending:]))
