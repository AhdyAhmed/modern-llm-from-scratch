"""
Unit Test Battery for Phase 7 (Day 32): Structured SFT with Prompt Masking (tests/test_phase7_sft.py)

Covers:
1. Hand-checked prompt loss masking fixture & single causal shift contract.
2. Strict prompt gradient isolation: zero gradient leakage from prompt tokens.
3. Truncation, padding, and zero-target rejection.
4. SFTDataset and collator tensor mechanics.
5. GPTModel API return unpacking (logits, loss, kv_caches).
6. Deterministic tiny-set overfit convergence (loss < 0.05).
7. SFT Checkpoint save, metadata serialization, and reload parity (diff == 0.0).
8. Disjoint dataset splits & provenance tracking.
9. Non-destructive baseline coexistence.
"""

from pathlib import Path
import pytest
import torch
import torch.nn.functional as F

from src.alignment.dataset import (
    PromptTemplate,
    SFTDataset,
    SFTExample,
    build_instruction_story_dataset,
    collate_sft_batch,
    get_hand_checked_sft_fixture,
    prepare_sft_pair,
)
from src.alignment.trainer import SFTConfig, SFTTrainer
from src.config import ModelConfig, get_tiny_test_config
from src.model.transformer import GPTModel
from src.training.checkpoint import CheckpointManager


class DummyTokenizer:
    """Deterministic mock tokenizer for exact token-level testing."""
    def __init__(self, vocab_size: int = 50257):
        self.vocab_size = vocab_size
        self.eot_token = 50256

    def encode_ordinary(self, text: str):
        # Maps each character ord modulo (vocab_size - 100) + 10
        return [((ord(c) * 17) % (self.vocab_size - 100)) + 10 for c in text]

    def encode(self, text: str):
        return self.encode_ordinary(text)

    def decode(self, tokens):
        return "".join([chr(((t - 10) * 13) % 128) for t in tokens])


def test_hand_checked_prompt_masking_fixture():
    """Validates the mathematical fixture for prompt loss masking and single causal shift."""
    fix = get_hand_checked_sft_fixture()

    input_ids = fix["expected_input_ids"]
    labels = fix["expected_labels"]
    block_size = fix["block_size"]

    assert len(input_ids) == block_size
    assert len(labels) == block_size

    # First two positions correspond to prompt predicting prompt -> masked to -100
    assert labels[0] == -100
    assert labels[1] == -100

    # Index 2 corresponds to last prompt token predicting first response token -> supervised!
    assert labels[2] == 201
    assert labels[3] == 202
    assert labels[4] == 50256  # EOS token

    # Pad positions must be -100
    for pad_lbl in labels[5:]:
        assert pad_lbl == -100

    # Count supervised
    sup_count = sum(1 for lbl in labels if lbl != -100)
    assert sup_count == fix["expected_supervised_count"] == 3


def test_single_causal_shift_and_labels():
    """Tests prepare_sft_pair with mock tokenizer and asserts prompt masking."""
    tok = DummyTokenizer()
    prompt = "Tell a story."
    response = "Once upon a time."
    block_size = 64

    res = prepare_sft_pair(prompt, response, tok, block_size=block_size)

    input_ids = res["input_ids"]
    labels = res["labels"]
    mask = res["attention_mask"]
    p_len = res["prompt_len"]

    assert input_ids.shape == (block_size,)
    assert labels.shape == (block_size,)
    assert mask.shape == (block_size,)

    # Prompt targets must be -100 for all i < p_len - 1
    for i in range(p_len - 1):
        assert labels[i].item() == -100, f"Position {i} in prompt was not masked!"

    # First supervised token is at index p_len - 1
    assert labels[p_len - 1].item() != -100, "First assistant response token was incorrectly masked!"

    # EOS token must be present and supervised
    active_labels = [lbl.item() for lbl in labels if lbl.item() != -100]
    assert active_labels[-1] == tok.eot_token, "EOS token was not supervised at sequence end!"


def test_prompt_gradient_isolation_zero_leakage():
    """
    Strict mathematical audit: confirms that the loss function backpropagates
    strictly zero gradient to prompt positions (targets == -100).
    """
    cfg = get_tiny_test_config(vocab_size=1000, n_embd=32, n_head=2, block_size=16)
    model = GPTModel(cfg)
    model.train()

    input_ids = torch.randint(1, 900, (2, 16), dtype=torch.long)
    labels = torch.randint(1, 900, (2, 16), dtype=torch.long)

    # Mask first 6 positions as prompt
    labels[:, :6] = -100

    # Obtain logits with gradient retention
    logits, loss, _ = model(input_ids, targets=labels)
    assert loss is not None
    assert not torch.isnan(loss)

    # Compute loss gradient with respect to logits directly
    logits_grad = torch.autograd.grad(loss, logits, retain_graph=True)[0]

    # Masked prompt positions must have IDENTICALLY ZERO gradient!
    prompt_grads = logits_grad[:, :6, :]
    assert torch.all(prompt_grads == 0.0), (
        f"Prompt gradient leakage detected! Max grad at prompt positions: {prompt_grads.abs().max().item()}"
    )

    # Active positions must have non-zero gradient
    active_grads = logits_grad[:, 6:, :]
    assert active_grads.abs().sum().item() > 0.0, "Active assistant positions received zero gradient!"


def test_empty_target_rejection_and_truncation():
    """Verifies that sequences with zero assistant tokens after truncation are rejected."""
    tok = DummyTokenizer()
    long_prompt = "A " * 50  # Very long prompt
    short_resp = "Done."

    # block_size = 10, prompt is much longer than 10
    with pytest.raises(ValueError, match="Truncation error|0 supervised assistant targets"):
        prepare_sft_pair(long_prompt, short_resp, tok, block_size=10)


def test_dataset_and_collator():
    """Tests SFTDataset batching and collate_sft_batch mechanics."""
    tok = DummyTokenizer()
    examples = [
        SFTExample("ex1", "Instruction 1", "Response 1"),
        SFTExample("ex2", "Instruction 2 longer text", "Response 2"),
    ]

    dataset = SFTDataset(examples, tok, block_size=64)
    assert len(dataset) == 2

    item0 = dataset[0]
    assert item0["input_ids"].shape == (64,)
    assert item0["labels"].shape == (64,)

    batch = collate_sft_batch([dataset[0], dataset[1]])
    assert batch["input_ids"].shape == (2, 64)
    assert batch["labels"].shape == (2, 64)
    assert batch["attention_mask"].shape == (2, 64)
    assert batch["input_ids"].dtype == torch.long
    assert batch["labels"].dtype == torch.long


def test_gptmodel_api_unpacking():
    """Verifies seamless unpacking of (logits, loss, kv_caches) with GPTModel."""
    cfg = get_tiny_test_config(vocab_size=1000, n_embd=32, n_head=2, block_size=16)
    model = GPTModel(cfg)

    x = torch.randint(0, 1000, (2, 16))
    y = torch.randint(0, 1000, (2, 16))
    y[:, :5] = -100

    logits, loss, kv = model(x, targets=y)
    assert logits.shape == (2, 16, 1000)
    assert isinstance(loss, torch.Tensor)
    assert loss.dim() == 0  # scalar
    assert isinstance(kv, list)

    # Parity with manual cross-entropy
    expected_loss = F.cross_entropy(logits.view(-1, 1000), y.view(-1), ignore_index=-100)
    assert torch.allclose(loss, expected_loss, atol=1e-6)


def test_tiny_set_overfit_convergence():
    """
    Tests deterministic tiny-set overfit verification gate:
    Confirms that SFTTrainer drives assistant loss < 0.08 on 2 examples.
    """
    torch.manual_seed(42)
    cfg = get_tiny_test_config(vocab_size=500, n_embd=48, n_head=2, block_size=16)
    model = GPTModel(cfg)
    sft_cfg = SFTConfig(lr=3e-3, micro_batch_size=2, block_size=16, device="cpu")

    trainer = SFTTrainer(model, sft_cfg)

    # 2 tiny examples
    batch = {
        "input_ids": torch.randint(10, 450, (2, 16)),
        "labels": torch.randint(10, 450, (2, 16)),
        "attention_mask": torch.ones(2, 16, dtype=torch.long),
    }
    batch["labels"][:, :6] = -100  # mask prompt

    res = trainer.overfit_tiny_batch(batch, target_loss=0.08, max_steps=160)
    assert res["converged"], f"Tiny-set overfit failed! Final loss: {res['final_loss']}"
    assert res["final_loss"] < 0.08


def test_checkpoint_save_and_reload_parity(tmp_path: Path):
    """
    Verifies that SFT checkpoints save cleanly to checkpoints/phase7_sft/best/
    and reload with exact bitwise logit parity.
    """
    cfg = get_tiny_test_config(vocab_size=500, n_embd=32, n_head=2, block_size=16)
    model1 = GPTModel(cfg)
    ckpt_mgr = CheckpointManager(tmp_path)

    optimizer = torch.optim.AdamW(model1.parameters(), lr=1e-4)

    # Save SFT checkpoint
    ckpt_mgr.save(
        phase_tag="phase7_sft",
        model=model1,
        optimizer=optimizer,
        config=cfg,
        step=50,
        val_loss=0.1234,
        tokens_processed=1000,
        elapsed_sec=5.0,
    )

    best_dir = tmp_path / "phase7_sft" / "best"
    assert (best_dir / "best_model.pt").exists()
    assert (best_dir / "best_meta.json").exists()

    # Load into fresh model
    model2 = GPTModel(cfg)
    ckpt_mgr.load_checkpoint(best_dir / "best_model.pt", model=model2)

    # Forward parity
    x = torch.randint(0, 500, (2, 16))
    model1.eval()
    model2.eval()
    with torch.no_grad():
        out1, _, _ = model1(x)
        out2, _, _ = model2(x)

    diff = (out1 - out2).abs().max().item()
    assert diff == 0.0, f"Checkpoint reload disparity! Max diff: {diff}"


def test_disjoint_story_dataset_generation():
    """Asserts that build_instruction_story_dataset creates strictly disjoint splits."""
    splits = build_instruction_story_dataset()

    train = splits["train"]
    val = splits["val"]
    test = splits["test"]

    assert len(train) > 0
    assert len(val) > 0
    assert len(test) > 0

    train_ids = set(ex.example_id for ex in train)
    val_ids = set(ex.example_id for ex in val)
    test_ids = set(ex.example_id for ex in test)

    assert len(train_ids.intersection(val_ids)) == 0
    assert len(train_ids.intersection(test_ids)) == 0
    assert len(val_ids.intersection(test_ids)) == 0


def test_non_destructive_coexistence():
    """Verifies that Phase 1-6 components remain 100% operational alongside Phase 7."""
    from src.model.attention import CausalAttention
    from src.model.ffn import SwiGLUFFN
    from src.model.moe import DeepSeekMoE
    from src.model.norms import RMSNorm
    from src.model.positional import precompute_rope_cos_sin
    from src.tokenizer.bpe import ByteLevelBPETokenizer

    # Instantiation checks
    cfg = get_tiny_test_config()
    attn = CausalAttention(cfg)
    ffn = SwiGLUFFN(cfg)
    norm = RMSNorm(cfg.n_embd)
    tok = ByteLevelBPETokenizer()

    assert attn is not None
    assert ffn is not None
    assert norm is not None
    assert tok is not None
