def emit_bytes(ids, lexicon):
    """Expand the DAG on demand without materializing an entire word table."""
    for token in ids:
        if type(token) is not int:
            raise ValueError('token id must be an integer')
        stack = [token]
        while stack:
            current = stack.pop()
            if 0 <= current < 256:
                yield bytes((current,))
            elif 257 <= current < lexicon.first_merge:
                yield lexicon.reserved.texts[current - 257].encode('utf-8')
            elif lexicon.first_merge <= current < lexicon.first_merge + len(lexicon.pairs):
                left, right = lexicon.pairs[current - lexicon.first_merge]
                stack.extend((right, left))
            else:
                raise ValueError(f'unknown or reserved padding id: {current}')
