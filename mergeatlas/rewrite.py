from collections import Counter
from .splice import splice

def rewrite(table, pair, token):
    result = Counter()
    for ids, weight in table.items():
        result[splice(ids, pair, token)] += weight
    return result
