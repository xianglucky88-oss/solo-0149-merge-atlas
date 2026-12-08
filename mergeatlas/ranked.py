from .splice import splice

def apply_ranks(sequence, lexicon):
    for token, pair in enumerate(lexicon.pairs, lexicon.first_merge):
        sequence = splice(sequence, pair, token, key=lambda span: span.token,
                          combine=lambda left, right, token: left.join(right, token))
    return sequence
