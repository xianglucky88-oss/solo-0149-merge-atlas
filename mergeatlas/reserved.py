from dataclasses import dataclass

@dataclass(frozen=True)
class Reserved:
    texts: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, 'texts', tuple(self.texts))
        if any(not isinstance(text, str) or not text for text in self.texts):
            raise ValueError('reserved markers must be nonempty text')
        if len(set(self.texts)) != len(self.texts):
            raise ValueError('duplicate reserved marker')

    def id_for(self, text):
        return 257 + self.texts.index(text)
