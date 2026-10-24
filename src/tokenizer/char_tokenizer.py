"""
Character-Level Tokenizer (src/tokenizer/char_tokenizer.py)

Lightweight tokenizer mapping individual unicode characters to token IDs.
Useful for TinyShakespeare baselines and initial sanity checks.
"""

from typing import Dict, List, Optional


class CharTokenizer:
    """Simple character-level tokenizer with save/load metadata dictionary."""

    def __init__(self, chars: Optional[List[str]] = None):
        if chars is not None:
            self.chars = sorted(list(set(chars)))
            self.vocab_size = len(self.chars)
            self.stoi: Dict[str, int] = {ch: i for i, ch in enumerate(self.chars)}
            self.itos: Dict[int, str] = {i: ch for i, ch in enumerate(self.chars)}
        else:
            self.chars = []
            self.vocab_size = 0
            self.stoi = {}
            self.itos = {}

    def fit(self, text: str):
        """Builds vocabulary from input text."""
        self.chars = sorted(list(set(text)))
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    def encode(self, text: str) -> List[int]:
        """Encodes string into list of token integer IDs."""
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, token_ids: List[int]) -> str:
        """Decodes list of token integer IDs back to string."""
        return "".join([self.itos[i] for i in token_ids if i in self.itos])

    def get_meta(self) -> Dict:
        """Exports metadata dictionary for persistence."""
        return {
            "tokenizer": "char",
            "vocab_size": self.vocab_size,
            "stoi": self.stoi,
            "itos": self.itos,
        }

    @classmethod
    def from_meta(cls, meta: Dict) -> "CharTokenizer":
        """Reconstructs tokenizer from metadata dictionary."""
        tok = cls()
        tok.vocab_size = meta["vocab_size"]
        tok.stoi = meta["stoi"]
        tok.itos = meta["itos"]
        tok.chars = sorted(list(tok.stoi.keys()))
        return tok
