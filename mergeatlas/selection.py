def choose(counts, min_support):
    if not counts:
        return None
    pair = min(counts, key=lambda p: (-counts[p], p))
    return pair if counts[pair] >= min_support else None
