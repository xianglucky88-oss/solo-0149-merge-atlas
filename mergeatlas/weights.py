from dataclasses import dataclass

@dataclass(frozen=True)
class CorpusEntry:
    text: str
    weight: int = 1

    def __post_init__(self):
        if not isinstance(self.text, str) or type(self.weight) is not int or self.weight <= 0:
            raise ValueError('expected text and positive integer weight')
