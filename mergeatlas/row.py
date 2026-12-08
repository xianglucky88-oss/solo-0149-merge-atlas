from dataclasses import dataclass

@dataclass(frozen=True)
class Row:
    ids: tuple[int, ...]
    mask: tuple[bool, ...]
    offsets: tuple[tuple[int, int] | None, ...]
    dropped: int
