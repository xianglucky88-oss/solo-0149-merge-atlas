"""Unicode normalization modes and source-byte provenance.

``RAW`` keeps the caller's bytes untouched.  ``NFC`` applies Unicode NFC to
ordinary text while reserved markers keep their literal identity.  For NFC mode
every encoded output byte carries the UTF-8 byte offsets of the source
codepoint(s) that produced it, so tokens can always be traced back to the
original text even when composition, singleton folding or canonical reordering
makes those ranges non-adjacent.
"""
import unicodedata

RAW = 'raw'
NFC = 'nfc'
MODES = (RAW, NFC)

_HANGUL_RANGES = ((0x1100, 0x11FF), (0x3131, 0x318F),
                  (0xA960, 0xA97F), (0xD7B0, 0xD7FF))


def require_mode(mode):
    if mode not in MODES:
        raise ValueError('unknown normalization mode')
    return mode


def _is_starter(ch):
    cp = ord(ch)
    return (unicodedata.combining(ch) == 0
            and not any(lo <= cp <= hi for lo, hi in _HANGUL_RANGES))


def _clusters(text):
    clusters = []
    current = []
    for ch in text:
        if _is_starter(ch) and current:
            clusters.append(''.join(current))
            current = []
        current.append(ch)
    if current:
        clusters.append(''.join(current))
    return clusters


def encode_provenance(text, mode):
    """Return ``(encoded, provenance)`` for one ordinary text run.

    ``encoded`` is the UTF-8 the tokenizer works on (raw or NFC bytes).
    ``provenance[i]`` is a tuple of source UTF-8 byte offsets that output byte
    ``i`` traces to.  In RAW mode every group is a single offset and the mapping
    is the identity; in NFC mode groups may overlap and reorder.
    """
    require_mode(mode)
    if mode is RAW:
        raw = text.encode('utf-8')
        return raw, tuple((i,) for i in range(len(raw)))

    # source codepoint byte blocks, indexed in text order
    blocks = []
    position = 0
    for ch in text:
        seg = ch.encode('utf-8')
        blocks.append((position, position + len(seg)))
        position += len(seg)

    out = bytearray()
    provenance = []
    source_id = 0
    for cluster in _clusters(text):
        # NFD elements tagged with their owning source codepoint index
        bag = []
        for ch in cluster:
            owner = source_id
            source_id += 1
            for decomposed in unicodedata.normalize('NFD', ch):
                bag.append((decomposed, owner))
        nfc = unicodedata.normalize('NFC', cluster)
        template = [d for c in nfc
                    for d in unicodedata.normalize('NFD', c)]
        remaining = list(bag)
        ordered = []
        for decomposed in template:
            match = next(item for item in remaining if item[0] == decomposed)
            remaining.remove(match)
            ordered.append(match)
        if remaining:
            raise ValueError('canonical equivalence lost during normalization')

        cursor = 0
        for c in nfc:
            own = unicodedata.normalize('NFD', c)
            group = ordered[cursor:cursor + len(own)]
            cursor += len(own)
            owners = []
            for _d, owner in group:
                if owner not in owners:
                    owners.append(owner)
            c_raw = c.encode('utf-8')
            merged = tuple(k for owner in owners
                           for k in range(*blocks[owner]))
            if len(merged) == len(c_raw):
                # identity, NFD->NFC composition and canonical reordering keep
                # the byte count: source slots map 1:1 onto the NFC output bytes
                provenance.extend((offset,) for offset in merged)
            else:
                # singleton folding changes the byte count: every NFC output
                # byte inherits the whole contributing source block
                provenance.extend(merged for _ in c_raw)
            out.extend(c_raw)
        if cursor != len(ordered):
            raise ValueError('canonical equivalence lost during normalization')
    return bytes(out), tuple(provenance)
