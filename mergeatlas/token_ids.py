def ids_for(spans):
    return tuple(span.token for span in spans)

def actual_ids(row):
    if len(row.ids) != len(row.mask):
        raise ValueError('inconsistent row shape')
    return tuple(token for token, real in zip(row.ids, row.mask) if real)
