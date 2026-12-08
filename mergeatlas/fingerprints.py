from .expand import emit_bytes

def shared_ids(before, after):
    """Compare bytes by token ID, excluding padding and absent IDs."""
    size = min(before.first_merge + len(before.pairs), after.first_merge + len(after.pairs))
    return tuple(i for i in range(257, size)
                 if b''.join(emit_bytes((i,), before)) == b''.join(emit_bytes((i,), after)))
