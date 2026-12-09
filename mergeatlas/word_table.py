from collections import Counter
from .explicit import Control, ordinary_atoms, parse
from .scan import pieces

def word_table(entries, reserved):
    table = Counter()
    for entry in entries:
        if reserved.explicit:
            for segment in parse(entry.text, reserved):
                if isinstance(segment, Control):
                    continue
                for chunk in ordinary_atoms(segment.atoms):
                    raw = b''.join(char.encode('utf-8') for char, _, _ in chunk)
                    table[tuple(raw)] += entry.weight
        else:
            for text, protected in pieces(entry.text, reserved):
                if not protected:
                    table[tuple(text.encode('utf-8'))] += entry.weight
    return table
