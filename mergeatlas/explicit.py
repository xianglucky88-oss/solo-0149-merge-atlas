"""Explicit marker protocol used by lexicons trained with explicit=True.

Marked text quotes control content instead of reserving spellings:

- ``⟦`` opens a control section and the next ``⟧`` closes it. A section
  holds one or more reserved marker spellings, longest match first, so
  markers that prefix each other or sit adjacent keep their identities.
- Ordinary text is taken literally, except that ``\\``, ``⟦`` and ``⟧``
  must be escaped with a backslash to appear in it.

A dangling escape, stray closer, unterminated or empty section, or a
section spelling that matches no reserved marker rejects the whole input.

Token spans tile the source text: section delimiters are carried by the
first and last marker of a section, and escape bytes by the first byte
of the character they quote.
"""
from dataclasses import dataclass
from itertools import groupby

OPEN = '⟦'
CLOSE = '⟧'
ESCAPE = '\\'
ESCAPED = (OPEN, CLOSE, ESCAPE)


@dataclass(frozen=True)
class Normal:
    """Ordinary text as (character, start, end) atoms over the source bytes."""
    atoms: tuple[tuple[str, int, int], ...]


@dataclass(frozen=True)
class Control:
    """One reserved marker; start/end cover its carrying source bytes."""
    marker: str
    start: int
    end: int


def check_markers(texts):
    if any(CLOSE in text for text in texts):
        raise ValueError('reserved marker contains the control close delimiter')


def parse(text, reserved):
    """Split marked text into Normal and Control segments over source bytes."""
    if not isinstance(text, str):
        raise TypeError('text must be a string')
    markers = sorted(reserved.texts, key=lambda item: (-len(item), item))
    segments = []
    atoms = []
    index = 0
    byte = 0

    def flush():
        if atoms:
            segments.append(Normal(tuple(atoms)))
            atoms.clear()

    while index < len(text):
        char = text[index]
        width = len(char.encode('utf-8'))
        if char == ESCAPE:
            if index + 1 >= len(text) or text[index + 1] not in ESCAPED:
                raise ValueError('invalid escape in marked text')
            following = text[index + 1]
            end = byte + width + len(following.encode('utf-8'))
            atoms.append((following, byte, end))
            byte = end
            index += 2
        elif char == CLOSE:
            raise ValueError('unmatched control close delimiter')
        elif char == OPEN:
            flush()
            byte, index = _section(text, index, byte, markers, segments)
        else:
            atoms.append((char, byte, byte + width))
            byte += width
            index += 1
    flush()
    return tuple(segments)


def _section(text, index, byte, markers, segments):
    close = text.find(CLOSE, index + 1)
    if close < 0:
        raise ValueError('unterminated control section')
    content = text[index + 1:close]
    if not content:
        raise ValueError('empty control section')
    cursor = byte + len(OPEN.encode('utf-8'))
    end = cursor + len(content.encode('utf-8')) + len(CLOSE.encode('utf-8'))
    spans = []
    position = 0
    while position < len(content):
        marker = next((item for item in markers if content.startswith(item, position)), None)
        if marker is None:
            raise ValueError('unknown control content in section')
        width = len(marker.encode('utf-8'))
        spans.append([marker, cursor, cursor + width])
        cursor += width
        position += len(marker)
    spans[0][1] = byte
    spans[-1][2] = end
    segments.extend(Control(marker, start, stop) for marker, start, stop in spans)
    return end, close + 1


def ordinary_atoms(atoms):
    """Group atoms into runs by whitespace class, like chunks.ordinary."""
    for _, run in groupby(atoms, key=lambda atom: atom[0].isspace()):
        yield tuple(run)


def source_ranges(atoms):
    """Byte-level source ranges; extra escape bytes ride the first byte."""
    ranges = []
    for char, start, end in atoms:
        count = len(char.encode('utf-8'))
        first = end - count + 1
        ranges.append((start, first))
        ranges.extend((first + i - 1, first + i) for i in range(1, count))
    return tuple(ranges)


def escape_text(text):
    """Quote protocol symbols so ordinary text re-encodes as itself."""
    return (text.replace(ESCAPE, ESCAPE + ESCAPE)
                .replace(OPEN, ESCAPE + OPEN)
                .replace(CLOSE, ESCAPE + CLOSE))


def render_marker(marker):
    return OPEN + marker + CLOSE
