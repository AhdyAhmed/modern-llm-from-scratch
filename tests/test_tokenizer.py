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
