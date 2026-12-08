from itertools import groupby

def ordinary(text):
    """Keep runs of whitespace separate from non-whitespace."""
    for _, run in groupby(text, str.isspace):
        yield ''.join(run)
