from .expand import emit_bytes
from .histogram import usage

def token_audit(texts, lexicon):
    return tuple((token, b''.join(emit_bytes((token,), lexicon)), count)
                 for token, count in usage(texts, lexicon))
