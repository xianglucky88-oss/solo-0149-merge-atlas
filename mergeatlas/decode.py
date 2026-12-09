from .expand import emit_bytes
from .explicit import escape_text, render_marker

def decode(ids, lexicon):
    if lexicon.reserved.explicit:
        return decode_marked(ids, lexicon)
    return b''.join(emit_bytes(ids, lexicon)).decode('utf-8', errors='strict')

def decode_marked(ids, lexicon):
    """Render marked text the same lexicon can encode right back."""
    output = []
    pending = []

    def flush():
        if pending:
            output.append(escape_text(b''.join(pending).decode('utf-8', errors='strict')))
            pending.clear()

    for token in ids:
        if type(token) is not int:
            raise ValueError('token id must be an integer')
        if 257 <= token < lexicon.first_merge:
            flush()
            output.append(render_marker(lexicon.reserved.texts[token - 257]))
        elif 0 <= token < 256 or lexicon.first_merge <= token < lexicon.first_merge + len(lexicon.pairs):
            pending.append(b''.join(emit_bytes((token,), lexicon)))
        else:
            raise ValueError(f'unknown or reserved padding id: {token}')
    flush()
    return ''.join(output)
