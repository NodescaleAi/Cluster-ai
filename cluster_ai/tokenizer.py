"""UTF-8 byte tokenizer: fixed vocabulary, multilingual and no unknown tokens."""


class ByteTokenizer:
    """Encode text as UTF-8 bytes. Token IDs are always in the range 0..255."""

    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("Tokenizer input must be a string.")
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int]) -> str:
        if not isinstance(token_ids, (list, tuple)):
            raise TypeError("Token IDs must be provided as a list or tuple.")
        if any(type(token_id) is not int for token_id in token_ids):
            raise ValueError("Token IDs must be integers between 0 and 255.")
        if any(token_id < 0 or token_id > 255 for token_id in token_ids):
            raise ValueError("Token IDs must be integers between 0 and 255.")
        return bytes(token_ids).decode("utf-8", errors="replace")

    def to_dict(self) -> dict:
        return {"type": "utf8_byte", "vocab_size": self.vocab_size}

    @classmethod
    def from_dict(cls, payload: dict) -> "ByteTokenizer":
        if payload != {"type": "utf8_byte", "vocab_size": 256}:
            raise ValueError("Unsupported or invalid tokenizer configuration.")
        return cls()
