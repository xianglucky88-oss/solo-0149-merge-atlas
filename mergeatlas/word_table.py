from collections import Counter
from .normalize import RAW, encode_provenance
from .scan import pieces


def word_table(entries, reserved, normalization=RAW):
    table = Counter()
    for entry in entries:
        for text, protected in pieces(entry.text, reserved):
            if not protected:
                encoded, _provenance = encode_provenance(text, normalization)
                table[tuple(encoded)] += entry.weight
    return table
