"""
Pure-Python Byte-Level Byte-Pair Encoding (BPE) Tokenizer (src/tokenizer/bpe.py)

Implements:
- Base vocabulary initialized with 256 individual UTF-8 bytes
- Regex pre-tokenization matching GPT-2 / GPT-4 word-boundary splitting patterns
- Iterative frequency-counted pair-merge training
- Special token handling (`<|endoftext|>`)
- Serialization and compression analysis
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

# Pre-tokenization regex split pattern (standard library re compatible)
GPT2_SPLIT_PATTERN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


def get_pair_stats(chunks: List[List[int]]) -> Dict[Tuple[int, int], int]:
    """Counts frequencies of consecutive token ID pairs across all word chunks."""
    stats: Dict[Tuple[int, int], int] = {}
    for chunk in chunks:
        for i in range(len(chunk) - 1):
            pair = (chunk[i], chunk[i + 1])
            stats[pair] = stats.get(pair, 0) + 1
    return stats


def merge_chunk(chunk: List[int], pair: Tuple[int, int], new_id: int) -> List[int]:
    """Replaces all occurrences of `pair` in `chunk` with `new_id`."""
    new_chunk: List[int] = []
    i = 0
    while i < len(chunk):
        if i < len(chunk) - 1 and chunk[i] == pair[0] and chunk[i + 1] == pair[1]:
            new_chunk.append(new_id)
            i += 2
        else:
            new_chunk.append(chunk[i])
            i += 1
    return new_chunk


class ByteLevelBPETokenizer:
    """Pure-Python Byte-Level BPE Tokenizer modeled after GPT-2 / GPT-4 tokenization."""

    def __init__(self, special_tokens: Optional[List[str]] = None):
        self.special_tokens = special_tokens or ["<|endoftext|>"]
        # Merges stored as: (p0, p1) -> new_token_id
        self.merges: Dict[Tuple[int, int], int] = {}
        # Vocabulary maps token_id -> bytes
        self.vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        # Special tokens mapped to integer IDs starting right after byte base
        self.special_token_to_id: Dict[str, int] = {}
        self.id_to_special_token: Dict[int, str] = {}
        self._init_special_tokens()

    def _init_special_tokens(self):
        curr_id = 256
        for tok in self.special_tokens:
            self.special_token_to_id[tok] = curr_id
            self.id_to_special_token[curr_id] = tok
            curr_id += 1

    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special_token_to_id)

    @property
    def n_vocab(self) -> int:
        return self.vocab_size

    @property
    def eot_token(self) -> int:
        return self.special_token_to_id.get("<|endoftext|>", 256)

    def train(self, text: str, target_vocab_size: int, verbose: bool = False):
        """
        Trains BPE merges until total vocabulary reaches target_vocab_size.
        """
        assert target_vocab_size > 256 + len(self.special_tokens), (
            f"target_vocab_size must be > {256 + len(self.special_tokens)}"
        )
        num_merges = target_vocab_size - 256 - len(self.special_tokens)

        # Pre-tokenize text into words using regex
        words = GPT2_SPLIT_PATTERN.findall(text)
        # Convert each word to raw UTF-8 byte lists
        chunks: List[List[int]] = [list(w.encode("utf-8")) for w in words]

        next_id = 256 + len(self.special_tokens)
        for i in range(num_merges):
            stats = get_pair_stats(chunks)
            if not stats:
                break
            # Find the most frequent consecutive pair
            best_pair = max(stats, key=stats.get)
            if stats[best_pair] < 2:
                # Diminishing returns: no pairs occur more than once
                break

            self.merges[best_pair] = next_id
            b0 = self.vocab.get(best_pair[0], bytes())
            b1 = self.vocab.get(best_pair[1], bytes())
            self.vocab[next_id] = b0 + b1

            chunks = [merge_chunk(chunk, best_pair, next_id) for chunk in chunks]
            if verbose and (i + 1) % 50 == 0:
                print(f"BPE Merge {i+1}/{num_merges}: {best_pair} -> {next_id} (freq {stats[best_pair]})")
            next_id += 1

    def encode(self, text: str, allowed_special: Optional[Set[str]] = None) -> List[int]:
        """Encodes text into a list of integer token IDs."""
        if allowed_special is None:
            allowed_special = set(self.special_token_to_id.keys())

        tokens: List[int] = []
        # Check special tokens first
        pattern = "(" + "|".join(re.escape(k) for k in self.special_token_to_id.keys()) + ")"
        subparts = re.split(pattern, text) if self.special_token_to_id else [text]

        for part in subparts:
            if not part:
                continue
            if part in self.special_token_to_id:
                if part in allowed_special:
                    tokens.append(self.special_token_to_id[part])
                else:
                    # Treat unknown special as plain text
                    tokens.extend(self._encode_text_chunk(part))
            else:
                tokens.extend(self._encode_text_chunk(part))

        return tokens

    def _encode_text_chunk(self, text: str) -> List[int]:
        words = GPT2_SPLIT_PATTERN.findall(text)
        ids: List[int] = []
        for word in words:
            chunk = list(word.encode("utf-8"))
            while len(chunk) >= 2:
                # Find the merge with the smallest assigned ID (first created)
                stats = [(pair, self.merges[pair]) for pair in zip(chunk, chunk[1:]) if pair in self.merges]
                if not stats:
                    break
                best_pair, new_id = min(stats, key=lambda x: x[1])
                chunk = merge_chunk(chunk, best_pair, new_id)
            ids.extend(chunk)
        return ids

    def decode(self, token_ids: List[int]) -> str:
        """Decodes integer token IDs back to a unicode string."""
        byte_chunks: List[bytes] = []
        for tid in token_ids:
            if tid in self.id_to_special_token:
                byte_chunks.append(self.id_to_special_token[tid].encode("utf-8"))
            elif tid in self.vocab:
                byte_chunks.append(self.vocab[tid])
            elif tid < 256:
                byte_chunks.append(bytes([tid]))
            else:
                byte_chunks.append(b"")
        return b"".join(byte_chunks).decode("utf-8", errors="replace")

    def compression_ratio(self, text: str) -> float:
        """Computes bytes-per-token compression ratio."""
        raw_bytes = len(text.encode("utf-8"))
        tokens = len(self.encode(text))
        return raw_bytes / max(1, tokens)

    def save(self, json_path: Path):
        """Serializes tokenizer merges and vocab to JSON."""
        data = {
            "special_tokens": self.special_tokens,
            "merges": [f"{p[0]},{p[1]}:{nid}" for p, nid in self.merges.items()],
            "vocab": {str(k): v.hex() for k, v in self.vocab.items()},
        }
        Path(json_path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, json_path: Path) -> "ByteLevelBPETokenizer":
        """Loads serialized tokenizer from JSON file."""
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        tok = cls(special_tokens=data.get("special_tokens"))
        tok.merges = {}
        for entry in data.get("merges", []):
            pair_str, nid_str = entry.split(":")
            p0, p1 = pair_str.split(",")
            tok.merges[(int(p0), int(p1))] = int(nid_str)
        tok.vocab = {int(k): bytes.fromhex(v) for k, v in data.get("vocab", {}).items()}
        return tok

    @classmethod
    def from_tiktoken(cls, encoding_name: str = "gpt2") -> Any:
        """
        Factory constructor returning a GPT-2 compatible tokenizer.
        If tiktoken is installed, wraps tiktoken.get_encoding(encoding_name).
        If tiktoken is unavailable, returns a fallback ByteLevelBPETokenizer instance.
        """
        try:
            import tiktoken
            enc = tiktoken.get_encoding(encoding_name)
            return TiktokenTokenizerWrapper(enc)
        except ImportError:
            return cls()


class TiktokenTokenizerWrapper:
    """
    Adapter wrapping a tiktoken.Encoding instance to guarantee uniform interface parity
    (encode, decode, vocab_size, n_vocab, eot_token) and safe pickle serialization.
    """

    def __init__(self, enc: Any):
        self._enc = enc
        self.vocab_size: int = getattr(enc, "n_vocab", 50257)
        self.n_vocab: int = self.vocab_size
        self.eot_token: int = getattr(enc, "eot_token", 50256)

    def encode(self, text: str, allowed_special: Any = "all") -> List[int]:
        if allowed_special is None:
            allowed_special = "all"
        elif isinstance(allowed_special, (list, tuple)):
            allowed_special = set(allowed_special)
        return self._enc.encode(text, allowed_special=allowed_special)

    def decode(self, tokens: List[int]) -> str:
        return self._enc.decode(tokens)

    def __getattr__(self, name: str) -> Any:
        if "_enc" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self._enc, name)

    def __len__(self) -> int:
        return self.vocab_size

    def __repr__(self) -> str:
        return f"TiktokenTokenizerWrapper({self._enc!r})"

