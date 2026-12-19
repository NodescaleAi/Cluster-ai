"""A small character-level tokenizer for the first Cluster AI milestone."""


class CharTokenizer:
    def __init__(self, text: str):
        if not text:
            raise ValueError("Tokenizer training text cannot be empty.")
        self.chars = sorted(set(text))
        self.stoi = {char: index for index, char in enumerate(self.chars)}
        self.itos = {index: char for char, index in self.stoi.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        unknown = sorted(set(text) - set(self.stoi))
        if unknown:
            raise ValueError(f"Text contains characters outside the vocabulary: {unknown!r}")
        return [self.stoi[char] for char in text]

    def decode(self, token_ids: list[int]) -> str:
        try:
            return "".join(self.itos[int(token_id)] for token_id in token_ids)
        except KeyError as exc:
            raise ValueError(f"Unknown token id: {exc.args[0]}") from exc

    def to_dict(self) -> dict:
        return {"chars": self.chars}

    @classmethod
    def from_dict(cls, payload: dict) -> "CharTokenizer":
        chars = payload.get("chars")
        if not isinstance(chars, list) or not chars:
            raise ValueError("Checkpoint contains an invalid tokenizer vocabulary.")
        tokenizer = cls("".join(chars))
        if tokenizer.chars != chars:
            raise ValueError("Checkpoint tokenizer vocabulary is not normalized.")
        return tokenizer
