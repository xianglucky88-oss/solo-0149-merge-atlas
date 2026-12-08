def cut(spans, limit, side):
    if type(limit) is not int or limit < 0 or side not in ('left', 'right'):
        raise ValueError('invalid truncation policy')
    if limit == 0:
        return ()
    return spans[-limit:] if side == 'left' else spans[:limit]
