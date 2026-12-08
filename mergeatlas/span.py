from dataclasses import dataclass

@dataclass(frozen=True)
class Span:
    token: int
    start: int
    end: int

    def join(self, right, token):
        if self.end != right.start:
            raise ValueError('merges require contiguous bytes')
        return Span(token, self.start, right.end)
