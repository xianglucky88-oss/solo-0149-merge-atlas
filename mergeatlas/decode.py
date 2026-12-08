from .expand import emit_bytes

def decode(ids, lexicon):
    return b''.join(emit_bytes(ids, lexicon)).decode('utf-8', errors='strict')
