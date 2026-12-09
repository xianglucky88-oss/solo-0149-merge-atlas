from dataclasses import dataclass
from .explicit import check_markers

@dataclass(frozen=True)
class Reserved:
    texts: tuple[str, ...] = ()
    explicit: bool = False

    def __post_init__(self):
        object.__setattr__(self, 'texts', tuple(self.texts))
        if type(self.explicit) is not bool:
            raise ValueError('explicit flag must be a boolean')
        if any(not isinstance(text, str) or not text for text in self.texts):
            raise ValueError('reserved markers must be nonempty text')
        if len(set(self.texts)) != len(self.texts):
            raise ValueError('duplicate reserved marker')
        if self.explicit:
            check_markers(self.texts)

    def id_for(self, text):
        return 257 + self.texts.index(text)
