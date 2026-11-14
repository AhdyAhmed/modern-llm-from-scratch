from pathlib import Path
from src.tokenizer.bpe import ByteLevelBPETokenizer
from src.tokenizer.char_tokenizer import CharTokenizer


def test_char_tokenizer():
    text = "hello world from gpt-from-scratch!"
    tok = CharTokenizer()
    tok.fit(text)

    ids = tok.encode(text)
    decoded = tok.decode(ids)
    assert decoded == text
    assert tok.vocab_size == len(set(text))

    meta = tok.get_meta()
    tok2 = CharTokenizer.from_meta(meta)
    assert tok2.decode(ids) == text


def test_bpe_tokenizer_train_encode_decode(tmp_path: Path):
    sample_text = (
        "Once upon a time in a small village, there lived a curious girl named Lily. "
        "Lily loved reading stories and exploring the forest. "
        "Every day, Lily found something new and exciting!"
    )
    bpe = ByteLevelBPETokenizer()
    bpe.train(sample_text, target_vocab_size=275)

    encoded = bpe.encode(sample_text)
    decoded = bpe.decode(encoded)
    assert decoded == sample_text

    # Test saving and loading
    save_path = tmp_path / "bpe_test.json"
    bpe.save(save_path)
    loaded_bpe = ByteLevelBPETokenizer.load(save_path)
    assert loaded_bpe.decode(encoded) == sample_text


def test_bpe_tokenizer_from_tiktoken():
    tok = ByteLevelBPETokenizer.from_tiktoken("gpt2")
    assert tok.vocab_size == 50257
    assert tok.n_vocab == 50257
    assert tok.eot_token == 50256
    assert len(tok) == 50257

    text = "Problem: A store has 24 apples. <|endoftext|>"
    ids = tok.encode(text)
    assert isinstance(ids, list)
    assert len(ids) > 0
    assert ids[-1] == 50256
    decoded = tok.decode(ids)
    assert decoded == text


def test_bpe_tokenizer_pickle_safety():
    import pickle
    tok = ByteLevelBPETokenizer.from_tiktoken("gpt2")
    dumped = pickle.dumps(tok)
    restored = pickle.loads(dumped)
    assert restored.vocab_size == tok.vocab_size
    assert restored.encode("math reasoning") == tok.encode("math reasoning")


def test_bpe_tokenizer_from_tiktoken_fallback(monkeypatch):
    import builtins
    orig_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "tiktoken":
            raise ImportError("Mocked missing tiktoken")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    tok = ByteLevelBPETokenizer.from_tiktoken("gpt2")
    assert isinstance(tok, ByteLevelBPETokenizer)
    assert tok.vocab_size >= 256
    assert tok.n_vocab == tok.vocab_size
    assert tok.eot_token == 256
    text = "Hello fallback!"
    assert tok.decode(tok.encode(text)) == text

