from collections import Counter
from .scan import pieces

def word_table(entries, reserved):
    table = Counter()
    for entry in entries:
        for text, protected in pieces(entry.text, reserved):
            if not protected:
                table[tuple(text.encode('utf-8'))] += entry.weight
    return table
