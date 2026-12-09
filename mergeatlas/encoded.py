from .normalize import RAW, encode_provenance
from .scan import pieces


def encoded_bytes(text, lexicon):
    """Full encoded UTF-8 stream (raw or NFC) the token positions refer to."""
    if lexicon.normalization is RAW:
        return text.encode('utf-8')
    chunks = []
    for run, protected in pieces(text, lexicon.reserved):
        if protected:
            chunks.append(run.encode('utf-8'))
        else:
            encoded, _provenance = encode_provenance(run, lexicon.normalization)
            chunks.append(encoded)
    return b''.join(chunks)
