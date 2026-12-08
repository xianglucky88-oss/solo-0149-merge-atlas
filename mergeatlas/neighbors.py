from collections import Counter

def frequencies(table):
    counts = Counter()
    for sequence, weight in table.items():
        for pair in zip(sequence, sequence[1:]):
            counts[pair] += weight
    return counts
