# Design Specification for Future Phases 3–7

> **Historical Audit Note (2026-10-24)**: This document originated on 2026-10-20 as the future design proposal. As of 2026-10-24, **Phases 3, 4, 5, 6, and Phase 7 Days 32, 33, and 34 (SFT, LoRA & DPO) are FULLY IMPLEMENTED & EMPIRICALLY VALIDATED ON GPU**. See [`docs/roadmap.md`](roadmap.md), [`README.md`](../README.md), and [`docs/10_phase7_parameter_efficient_alignment.md`](10_phase7_parameter_efficient_alignment.md) for live telemetry and ground-truth checkpoint metadata.
>
> Status: **Phases 3–6 and Phase 7 (Days 32–34) Completed; Day 35 (GRPO Reasoning) Active**.

This specification and the [future experiment protocol](future_experiments.md) govern work in the [roadmap](roadmap.md). Phase 1 and Phase 2 remain completed, frozen records: their roadmap sections, code behavior, notebooks, datasets, checkpoints, observations, and reported results are strictly preserved.

## 1. What the project actually contains

“Present” means source exists; it does not mean the future phase has passed its completion gates.

| Area | Evidence in the current workspace | Future work required |
| :--- | :--- | :--- |
| Training engine | [Trainer](../src/training/train.py), [optimizer](../src/training/optimizer.py), and [scheduler](../src/training/scheduler.py) already implement grouped AdamW, accumulation, AMP, clipping, warmup, and cosine decay. | Explicit runtime controls, fixed run plans, reproducible evaluation/resumption, and controlled measurements. AMP is automatically enabled on CUDA today, so a phase label does not establish that its run used FP32. |
| Attention | [attention.py](../src/model/attention.py) has explicit attention, SDPA, an educational tiled reference, GQA/MQA, and concatenated KV tensors. | Backend evidence, backward parity, offset-aware cached masks, bounded cache ownership, and transient-memory measurements. |
| Dense architecture | [norms.py](../src/model/norms.py), [positional.py](../src/model/positional.py), [ffn.py](../src/model/ffn.py), and [config.py](../src/config.py) contain RMSNorm, basic RoPE, an NTK helper, SwiGLU, and QK normalization. | Controlled ablations, dtype stability, explicit FFN width, integrated position policies, and evidence for choosing a final preset. |
| Inference workflow | [Phase 5 notebook](../notebooks/phase5_inference_engine/01_kv_cache_and_quantization.ipynb) loads a checkpoint and times cached/uncached generation. | Separate prefill/decode metrics, quantization, cache allocator APIs, and correctness coverage beyond one appended token. `src/inference/` does not yet exist. |
| Sparse architecture | [SparseMoEFFN](../src/model/ffn.py) has shared/routed experts and a mutable routing-bias prototype; Phase 6 notebooks train on TinyStories. | Side-effect-free forwards, configurable balancing modes and expert width, dispatch validation, and compute accounting. MLA, MTP, and FineWeb-Edu ingestion are not implemented. |
| Post-training | Phase 7 notebooks contain SFT/DPO demonstration cells and synthetic examples. | Resolve model/checkpoint API mismatches, label shifting, datasets and evaluation; implement LoRA and GRPO. `src/alignment/` does not yet exist. |
| Data and artifacts | [cache manager](../src/data/drive_cache.py), [checkpoint manager](../src/training/checkpoint.py), and [observer](../src/training/observer.py) support the existing workflow. | Future versioned manifests, strict dataset routing, run identity, stable telemetry schemas, transactional checkpoint publication, and restored training state. |

The saved [baseline metadata](../checkpoints/phase2_gpt2_baseline/best/best_meta.json) specifies vocabulary **50,257**, context **256**, width **384**, six layers, and six query/KV heads. Use those recorded values when defining a future control; constructor defaults of context 512 or vocabulary 50,304 are not the recorded configuration. Tokenizer identity must also be checked against the actual dataset cache.

## 2. Boundaries, dependencies, and module ownership

Keep Python/PyTorch implementations transparent. Optimized PyTorch primitives are permitted behind reference implementations and explicit capability checks. A Python allocator or dequantization demonstration must not be described as a fused serving kernel.

```mermaid
flowchart TD
    P3["Phase 3: reproducible training and measurements"]
    P4["Phase 4: validated modern dense model"]
    P5["Phase 5: correct cached inference and compression"]
    P6["Phase 6: controlled sparse MoE experiments"]
    P7["Phase 7: task-specific SFT, LoRA and DPO"]
    R["Conditional GRPO pilot"]
    P3 --> P4
    P4 --> P5
    P4 --> P6
    P4 --> P7
    P7 --> R
    P5 -->|"validated rollout generation"| R
```

Phase 6 is not a prerequisite for Phase 7. MLA/MTP are independent research extensions after the MoE core. DPO and GRPO may branch separately from an accepted SFT model; DPO is not a mathematical prerequisite for GRPO.

Proposed boundaries below describe future files/contracts, not currently importable modules:

| Boundary | Responsibility | Compatibility requirement |
| :--- | :--- | :--- |
| Future experiment runner/config | Model settings, training plan, runtime/backend policy, dataset identity, evaluation policy. | Keep architecture separate from hardware and run state; preserve existing constructors and completed workflows. |
| Future evaluation helpers | Fixed validation windows, completion scoring, latency measurements, result schemas. | Do not reuse training RNG or compare incompatible datasets/tokenizers in one PPL ranking. |
| `src/inference/` | Cache lifecycle, prefill/decode interface, quantized copies, optional paging/speculation. | Load base weights read-only; export derivatives under new future run identities. |
| Future MoE integration | Router statistics, balancing update, expert dispatch, loss components. | Training orchestration owns mutations; forward recomputation must not mutate global state. |
| `src/alignment/` | Structured batches, loss masks, LoRA, DPO and optional GRPO. | Adapt the existing `(logits, loss, caches)` model return value explicitly. |

Use new adapters and opt-in settings when shared modules eventually need extension. Do not rename, overwrite, clean up, or migrate Phase 1/2 artifacts. Compatibility failures block a future change; they do not justify editing completed phase records.

### 2.1 Central Base & Phase-Isolated Extension Standard (DRY Mandate)

All future development across Phases 3–7 and beyond must strictly implement the project's DRY architectural contract:
1. **Central Base Modules**: All shared functionality across phases resides in dedicated base modules:
   - Configuration: `configs/base.py` (`ModelConfig` and validation).
   - Model: `src/model/base.py` (`BaseTransformerBlock` and `BaseGPTModel`).
   - Training: `src/training/base_trainer.py` (`BaseTrainer`), `src/training/optimizer_base.py`, `src/training/benchmark_base.py`.
   - Data: `src/data/base_dataset.py` (memmap streaming, offset slicing $y=x[1:]$, pad collation).
   - Verification: `scripts/verify_common.py` (`run_check`, `execute_audit_suite`).
2. **Phase-Specific Extensions**: Phase-specific logic (e.g. Phase 7 LoRA, DPO, GRPO) must reside strictly in phase-specific files (e.g., `configs/phaseX.py`, `src/model/phaseX_model.py`, `src/training/trainer_phaseX.py`, `src/data/phaseX_data.py`, `scripts/verify_phaseX.py`, `tests/test_phaseX_*.py`). Never duplicate base mechanics across phase files.
3. **Immutability & Zero Regression**: New phase implementations must be 100% non-destructive and preserve backward compatibility with all prior phases and checkpoints. All 118+ existing unit tests and 13+ pre-flight verification checks must continue to pass without modification.

## 3. Phase 3: training correctness before performance claims

### 3.1 Run plan and update semantics

Define architecture, dataset/tokenizer hashes, initialization seed, total token budget, effective batch, LR schedule horizon, evaluation cadence, and runtime policy before allocating the model. Serialize the resolved plan. A wall-clock cap may end a session; it must not redefine warmup or decay on resume.

For fixed-length pretraining on one device:

`tokens_per_update = micro_batch_size × sequence_length × accumulation_steps`.

Track attempted updates, successful optimizer updates, tokens processed, and overflow skips separately. Future schedules advance on successful optimizer updates, with the convention recorded in the run plan. Retain the original horizon on resume. An intentional schedule extension or batch change creates a new experiment identity.

Accumulate scaled gradients over the effective batch; then unscale once, clip, step, and update the scaler. BF16 and FP16 are separate policies; FP16 uses scaling. With unequal valid-token counts, normalize summed loss by the effective batch's total valid targets instead of averaging microbatch means. This ordering follows the [PyTorch AMP examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html).

Activation checkpointing is a planned opt-in. Verify gradients with dropout/RNG handling and prohibit training caches or mutable router updates during recomputation. Compile support is a separate opt-in with eager fallback and separately reported compile time.

### 3.2 Attention and precision experiments

Compare explicit attention, the tiled educational reference, and supported SDPA backends on the same tensors. Test outputs, input/parameter gradients, causality, and dropout-disabled evaluation before timing.

SDPA chooses among available implementations; calling it does not prove FlashAttention executed. Record actual dispatch when verifiable, otherwise label it `SDPA / backend unverified`. Pass zero dropout in evaluation. For a cached chunk beginning at position `p`, query `i` may attend only to valid keys `j <= p+i`; use an explicit offset-aware mask with `is_causal=False` for the reference path. Non-square `is_causal=True` uses upper-left alignment, which is not this cached-chunk contract. See the [SDPA API](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).

Query device/runtime capability before requesting fused AdamW, native BF16, TF32, compilation, or a particular attention backend. Unsupported combinations are recorded as unavailable, not failed model experiments. Record installed versions; the repository's broad dependency lower bounds do not establish availability of newer APIs.

Keep the baseline vocabulary and context fixed for the primary comparison. Vocabulary padding is optional: inactive rows must be excluded from output probabilities, loss, and sampling; preserve tokenizer IDs and document checkpoint compatibility. Changing vocabulary or context is a separate experiment, not a free speed optimization.

### 3.3 Handoff

Promote a measured runtime profile only after numerical checks, accumulation equivalence, fixed-plan resume checks, finite-loss training, and a repeated performance report. No minimum multiplier is promised. Retain a correct slower profile when the hardware or workload does not benefit.

## 4. Phase 4: modern dense architecture as controlled experiments

Start with the recorded small-model dimensions and an accepted Phase 3 training profile. Train architectural variants from scratch with paired seeds and equal token budgets. Loading GPT-2 weights into a changed RoPE/SwiGLU/GQA architecture is a separate conversion experiment, not the default.

| Experiment | Controlled change | Required evidence |
| :--- | :--- | :--- |
| RMSNorm | Replace residual-stream LayerNorm, hold all other settings fixed. | FP32 reductions where needed, output dtype preservation, finite backward pass, small/large input stability. Existing presets already use `bias=False`; do not count bias removal as a new gain. |
| RoPE | Replace learned positions; keep context 256 initially. | Even rotary dimension, absolute offset tests, cached/full-prefix parity, and no dependence on future tokens. Rotation gives relative-position structure, not guaranteed distance decay or extrapolation quality. |
| SwiGLU | Change the FFN with explicit hidden width. | Report actual FFN and total parameters. `8d/3` approximately matches a bias-free `4d` GELU FFN; rounding generally changes the budget. At `d=384`, hidden width 1,024 matches FFN matrix counts. |
| GQA/MQA | Sweep `H_KV ∈ {6, 2, 1}` with `H_Q=6`. | Divisibility, gradient and cache checks, quality, persistent cache bytes and transient peak memory. Do not change head count and several other dimensions in the same ablation. |
| QK normalization | Enable the existing per-head variant separately. | State the precise normalization and score scaling; document its position relative to RoPE. Keep it only if stability/quality measurements justify it. |
| Integration | Combine accepted components. | Record cumulative changes, interactions, actual model size, held-out NLL, throughput and memory. |

For GQA, reduced KV heads save persistent cache storage; expansion via `repeat_interleave` may still allocate query-head-sized intermediates. The [GQA paper](https://arxiv.org/abs/2305.13245) motivates the tradeoff, but quality and speed at this project's scale remain experimental.

Keep tied embeddings for the core profile. Untying them adds a substantial vocabulary projection at this model size and belongs in its own parameter-budget comparison. Describe architectures by implemented components, without inferring undocumented proprietary model internals.

### 4.1 Context extension is a separate gated study

After a valid short-context RoPE checkpoint exists, compare unscaled RoPE, one explicitly specified interpolation method, and optionally [YaRN](https://arxiv.org/abs/2309.00071). The current NTK helper is not an integrated context-extension feature.

Use matched long documents, score the same target positions, and report NLL by position bucket. Record whether extra long-context training occurred and its token budget. Learned absolute embeddings have no valid untouched continuation beyond their table; mark those cells unsupported, or label a separately trained/resized control.

Fix a request's RoPE scaling policy before prefill. Changing frequencies as the sequence grows would invalidate already-rotated cached keys unless the cache is rebuilt consistently. Cache correctness and maximum supported positions must pass before longer generation. Neither extended tables nor low training loss establishes long-context reasoning.

## 5. Phase 5: inference contracts

### 5.1 Core cache interface

Proposed operations are `prefill(input_ids, valid_lengths)`, `decode(next_ids, cache)`, `reset`, and `release`. Return logits, updated cache state, and explicit lengths. Preserve the existing model API through an adapter.

Allocate per-layer K/V buffers shaped `[B, H_KV, capacity, head_dim]`; store written length and absolute next position separately. Check device, dtype, head layout, batch ownership, and position limits before writes. The core overflow policy is **error before mutation**, without silently cropping a prompt or wrapping learned position IDs.

Required cases:

- Empty/invalid inputs are rejected explicitly; prompt lengths 1 and capacity are handled according to the documented generation budget.
- Prefill once, decode one token repeatedly, and decode cached chunks of lengths 2 and 4 match a full causal reference at every valid position.
- MHA, GQA, learned positions, RoPE, and supported attention backends obey the same position contract.
- Resetting/reusing a slot cannot expose previous request tokens. Stale or released cache handles fail.
- Padding masks exclude invalid keys. Qualify batch size one first. Batched support must then track per-row lengths and active masks: even equal-length prompts become ragged when rows finish at different times.
- Greedy and sampled generation stop per sequence on real EOS or the requested length; finished rows do not keep extending their cache. Generation requires evaluation behavior and restores the caller's previous train/eval mode on exit.

Persistent dense cache storage is:

`2 × layers × batch × capacity × H_KV × head_dim × bytes_per_element`.

Report allocated capacity and used tokens separately. Avoid token-by-token `torch.cat` in the planned optimized path; measure allocator overhead and peak memory as well as this formula.

### 5.2 Measurement and quantization

Measure tokenization separately, then synchronized prefill/TTFT, warmed per-token decode latency, total generation time, and tokens/sec. Use identical prompts, output lengths, dtype, batch and sampling policy. Report median and tail latency with repetition counts; evaluate weights before and after transformation on the same fixed validation targets.

Core quantization is an educational per-output-channel symmetric INT8 weight-only copy: define zero-scale handling, rounding/clamping, scale dtype, excluded layers, serialized metadata, and dequantized-reference parity. Include scales and temporary dequantization buffers in memory accounting. Dynamic CPU quantization, GPU weight-only storage, and fused GPU integer kernels are distinct experiments.

INT4 is optional after INT8: specify signedness/zero-point, group axis/size, odd-size padding, nibble order, packing round-trip, and quality limits before running. A dequantize-then-floating-matmul reference demonstrates compression; latency improvement requires measurement and an appropriate kernel.

### 5.3 Research extensions

| Extension | Entry condition | Acceptance boundary |
| :--- | :--- | :--- |
| Sliding window / ring buffer / sinks | Core RoPE cache passes; window and sink policy fixed. | Compare against a reference using the same retained positions and mask, including wraparound. This changes model context and is not equivalent to full-context attention. Report quality loss and memory bound. |
| Paged block manager | Contiguous-cache lifecycle and batch tests pass. | Check allocate/free/reuse, exhaustion, block boundaries, no aliasing, and internal fragmentation. A gather-based Python simulation is an allocator study, not a claim to implement the fused [PagedAttention](https://arxiv.org/abs/2309.06180) kernel. |
| Speculative decoding | Cached multi-token verification and truncation/rollback pass; useful draft model exists. | Same tokenizer and target sampling policy; distributional tests, rollback/EOS cases, acceptance and end-to-end speed including draft cost. |

For exact speculative sampling, proposal token `x` is accepted with `min(1, p(x)/q(x))`; a rejection samples the normalized positive residual `(p-q)+`. An all-accepted block also samples the target bonus token. Manage both caches after rejection. Use the actual sampling distributions, including any temperature/filtering, and validate on a tiny categorical example before model benchmarking. Identical random-seed strings are not a distributional proof. See [speculative sampling](https://arxiv.org/abs/2302.01318).

## 6. Phase 6: sparse MoE, then optional latent attention

### 6.1 Core MoE contract

Keep the initial dataset/tokenizer identical to the dense control. Default to the existing conceptual shape: **one shared expert, eight routed experts, top two selected**. Expert hidden width must be explicit.

Proposed forward returns the transformed tensor, an optional differentiable auxiliary loss, and detached router statistics. A simple serial dispatcher remains the numerical reference; sorting/grouped dispatch is an optimization after equivalence checks.

Require exactly `K` distinct assignments per token, finite normalized routed weights, correct scatter-add ordering, defined behavior for empty experts, no silent token dropping, and permutation-equivariant token handling. Always-active shared experts are counted separately. Test router and selected-expert gradients; unselected experts need not receive gradients for that batch.

Hold the router scoring rule fixed across the three balancing modes. For the first comparison, use softmax probabilities as both affinities and the source of `p_e`; evaluate the existing sigmoid-affinity controller in a separately named scoring ablation. Do not attribute a simultaneous scoring change to balancing.

Compare three explicitly named balancing modes:

1. No balancing.
2. Auxiliary loss: define `f_e = assignments_e / (valid_tokens × K)` and `p_e` as the mean softmax probability for expert `e` over valid tokens, then use the documented project convention `lambda × E × sum(f_e × p_e)`. Report LM loss and auxiliary loss separately.
3. Selection-bias balancing: top-K selection uses affinity plus non-gradient bias; mixture weights use the selected **unbiased** affinities with explicit normalization. Aggregate valid-token counts over accumulation; update bias once after a successful optimizer step. No mutation during evaluation, recomputation, or overflow skips.

The bias controller's sign, rate, tie policy, and optional smoothing must be recorded. Save its state. Existing forward-time mutation must be isolated from the future path before combining MoE with activation checkpointing. These are educational variants inspired by [DeepSeekMoE](https://arxiv.org/abs/2401.06066) and [DeepSeek-V3](https://arxiv.org/html/2412.19437v2), not claims to reproduce their full training systems.

### 6.2 Fair comparisons and data scale

For bias-free expert FFNs, matrix parameters are approximately `3 × d × expert_hidden_width` each. Count shared experts, selected experts, router, attention, norms, embeddings/output projection, and total stored parameters separately. State whether “active parameters” counts the entire embedding table or only accessed rows; never equate it directly with measured FLOPs.

At width 384, the current dense hidden width is 1,024; current MoE experts use 576. One shared plus two selected experts therefore have **1,990,656 active FFN matrix parameters per layer**, versus **1,179,648** for dense SwiGLU. Existing presets are not an equal-compute pair. Parameterize expert width and report residual mismatches; dispatch overhead and optimizer storage still matter.

Run the dense control and MoE on the same data budget and runtime. Report expert load histogram, entropy, maximum/mean load, empty-expert frequency, LM NLL, actual throughput and memory. Routing collapse and MoE quality improvements are hypotheses, not required outcomes.

A later [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) pilot requires an explicit builder, pinned revision/subset, document-level split, tokenizer fingerprint, token cap and cache verification. Write bounded chunks incrementally; the current TinyStories builder's accumulation of all token IDs in a Python list is not the larger-corpus design. Start with a bounded sample after a throughput pilot. A one-billion-token run is optional and requires a projected runtime/storage budget. Dense and MoE must both be retrained or continued under an explicitly matched protocol; never compare their PPL across different corpora.

### 6.3 MLA and MTP extensions

MLA follows an independent reference-first track: expanded K/V reference, decoupled rotary keys, then compressed-cache inference. Specify which normalized latent is cached, latent/rotary dimensions, absolute offsets, and matrix absorption. Compare absorbed vs. expanded logits before measuring speed. Cache bytes are `layers × batch × capacity × (latent_dim + rotary_key_dim) × element_bytes`, excluding weights and temporary buffers. At small dimensions MLA is not automatically smaller than GQA. See [DeepSeek-V2](https://arxiv.org/abs/2405.04434).

MTP follows only after a stable next-token baseline: specify additional prediction offsets, shifted inputs, valid boundary masks, shared weights, depth and loss weights. Prevent access to target tokens through unshifted inputs. Report next-token NLL independently of auxiliary loss. A simple extra prediction head is an educational variant; a sequential [DeepSeek-V3 MTP](https://arxiv.org/html/2412.19437v2) reproduction requires its actual conditioning structure. Using MTP for speculative decoding still requires an exact verification algorithm.

## 7. Phase 7: bounded, measurable post-training

The goal at this scale is a correct learning pipeline and measurable performance on narrow tasks. Fluent TinyStories generation does not establish instruction-following or arithmetic competence. Do not promise a general assistant, emergent reasoning, or a particular trace style.

### 7.1 Data and SFT

Start from an accepted Phase 6 (`phase6_deepseek_moe`) or Phase 4 (`phase4_modern_dense`) checkpoint and its tokenizer. Use ordinary textual role delimiters and an existing EOS token initially. New special-token IDs require a separate tokenizer/embedding/output migration with matching cache identities; text resembling a tag is not automatically a special token.

**Target Hugging Face Dataset**: [`roneneldan/TinyStoriesInstruct`](https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct) (with parquet mirror `skeskinen/TinyStories-Instruct-hf`).
* **Source & Authority**: The official instruction dataset authored by Ronen Eldan (Microsoft Research) directly tailored for small language models pre-trained on TinyStories.
* **Schema**: Features and target word constraints (e.g., `Words: ...`, `Features: Dialogue, MoralValue`) paired with full short stories terminating in `<|endoftext|>`.
* **Cohort Size**: 5,000 training examples, 500 validation examples, 500 held-out test examples.

Define structured records with `example_id`, task/source, split, messages or prompt/response, tokenizer/template version, and provenance. Split/deduplicate before formatting or tokenization. Keep generated task templates and problem families separated across training, validation, and final evaluation. Toy examples are smoke fixtures only.

Construct the unshifted conversation tokens and assistant/EOS supervision mask first. Produce `input_ids = tokens[:-1]` and `labels = masked_tokens[1:]` exactly once. `GPTModel` already compares supplied labels to same-position logits; do not shift again inside the scorer. Padding, prompt, and non-assistant roles use `-100`; attention masking and loss masking are distinct. Reject examples with no supervised targets after truncation.

Prefer padded independent examples for the first implementation. If packing is introduced, isolate examples with a block-diagonal attention policy and correct positions, rather than relying on loss masking to prevent cross-example leakage.

Pass gates in order: hand-inspected token/label fixture; loss and gradient checks; tiny-set overfit; checkpoint reload parity; then held-out task evaluation. Track answer accuracy/adherence, invalid/truncated completions, assistant-token NLL, and base-task retention separately.

**Day 32 SFT Validation Milestone**: Completed and empirically validated on Phase 6 Sparse DeepSeekMoE (`checkpoints/phase7_sft_moe/best/best_model.pt`). Best held-out assistant NLL reached **1.3052 (PPL 3.69)** down from pre-SFT baseline **1.8181 (PPL 6.16)**. MoE routing audits over 100 validation sequences confirmed zero routing collapse (entropy ~2.06–2.07 vs theoretical max 2.0794 across all 8 routed experts). Hardware-adaptive Tier 3 VRAM policy (micro-batch 64, grad accum 2) safely saturated **~19.1 GB VRAM (~87%)** on 24GB L4 GPU with zero OOM risk. Zero API keys committed: credentials managed strictly via `.env` / `.env.example` and `resolve_hf_token()`.

![Phase 7 SFT Dashboard](assets/phase7_sft_moe_curves.png)

### 7.2 LoRA

Use frozen base weights with `W_effective = W0 + (alpha/r) BA`; initialize `B=0` and record target modules, rank, scale and dropout. First confirm identical initial logits and zero base gradients. Count actual trainable parameters; a fixed “under 2%” claim is not valid for every rank/module choice.

**Target Dataset**: Use the **exact same `roneneldan/TinyStoriesInstruct` cohort** and budget (5,000 samples, 150 steps) as Day 32 to guarantee a controlled, scientific comparison isolating rank $r \in \{4, 8, 16\}$ against full SFT without data distribution confounding.

Compare small ranks such as 4, 8 and 16 under the same SFT budget. Verify merge/unmerge equivalence, prevent double merging, and reload the adapter with its exact base checkpoint hash. Report optimizer memory and activation memory separately.

### 7.3 DPO

> **Empirical Completion Status (2026-10-24)**: Day 34 DPO is **COMPLETED & EMPIRICALLY VALIDATED ON NVIDIA L4 GPU**.
> - **Dataset**: [`tanquangduong/TinyStories_Preference`](https://huggingface.co/datasets/tanquangduong/TinyStories_Preference) (9,000 train / 500 val / 500 test pairs).
> - **Invariants**: Verified Step-0 $\ln(2) \approx 0.693147$ fixture ($1.90\text{e-}9$ delta), completion-only log-prob masking, and strictly frozen reference policy ($0.00\text{e+}00$ reference gradient).
> - **Empirical Milestones**: Best Val DPO Loss **`1.26e-6`**, **`100.0%`** pairwise preference accuracy ($0$ inversions), **`+17.84`** implicit reward margin, $185.35$ vs $68.94$ mean token length.
> - **Checkpoint**: `checkpoints/phase7_dpo_moe/best/best_model.pt` ($515.0\text{ MB}$, `best_meta.json`).
> - **Full Report & Telemetry**: See [`logs/observations/phase7_dpo_moe.md`](../logs/observations/phase7_dpo_moe.md) and [`docs/10_phase7_parameter_efficient_alignment.md`](10_phase7_parameter_efficient_alignment.md).

**Target Hugging Face Dataset**: [`tanquangduong/TinyStories_Preference`](https://huggingface.co/datasets/tanquangduong/TinyStories_Preference) (Verified open Parquet format).
* **Format**: Binarized preference triples: `(prompt, chosen, rejected)`.
* **Task**: Chosen responses satisfy story prompt constraints (dialogue, vocabulary, moral conclusion); rejected responses contain hallucinations, rule violations, or ungrounded endings.
* **Cohort Size**: 9,000 training pairs, 500 validation pairs, 500 test pairs.

Each record contains one prompt and complete chosen/rejected responses. Sum shifted completion-token log probabilities, including EOS under a fixed rule, and exclude prompt/padding. Avoid truncation that erases the preference or leaves an empty response.

With `delta = (logp_chosen - logp_rejected) - (logref_chosen - logref_rejected)`, minimize `-logsigmoid(beta × delta)`. At identical policy/reference weights, each pair has loss `log(2)`. Verify sign, masking and reference immutability. This follows [DPO](https://arxiv.org/abs/2305.18290).

The reference must be the accepted SFT policy. Disabling an adapter represents that reference only if the remaining base already equals the SFT model, for example after merging SFT and creating a new DPO adapter. Otherwise keep a frozen SFT copy/adapter or fingerprinted cached reference scores.

Measure held-out preference accuracy, reward margin, response length, task accuracy and base-task retention. Reference-relative preference scores alone do not establish better answers. DPO must use validation-selected checkpoints and a separate final evaluation set.

### 7.4 Conditional GRPO pilot

**Target Hugging Face Dataset**: [`ChilleD/SVAMP`](https://huggingface.co/datasets/ChilleD/SVAMP) and 1-to-2 step arithmetic subsets of [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k).
* **Task**: Elementary grade-school word arithmetic with deterministic numeric ground truth.
* **Cohort Size**: 1,500 prompt rollouts, 200 validation prompts, 200 test prompts.

Entry requires correct rollout generation, an independently tested deterministic answer verifier, and an SFT pilot producing both successes and failures. Start with simple arithmetic and bounded response lengths. If groups consistently have identical rewards, record insufficient signal and return to SFT/task design.

Use a declared outcome-supervised GRPO variant. Freeze the behavior policy for each rollout batch; store its sampled-token log probabilities. Keep a separate frozen reference. Compute group-standardized advantages (population standard deviation plus epsilon), a clipped current/behavior token probability ratio, and a reference KL term; average valid response tokens per completion, then completions/groups. This follows the [DeepSeekMath GRPO objective](https://arxiv.org/html/2402.03300v3).

The first pilot samples at temperature 1 without top-k/top-p, so behavior log probabilities match the rollout distribution. Future filtering requires a consistent distribution/ratio definition. Mask prompts, padding and post-EOS tokens. Zero-variance groups have zero reward advantage and must be counted; declare whether the KL-only update remains. Bound group size, generated tokens and update reuse.

Test verifier edge cases without executing generated code, reward sign, clipping, detached old/reference scores, finite KL, EOS/truncation and a toy update direction. Use final-answer correctness; tag formatting is a diagnostic, not evidence of reasoning. Report held-out pass@1, success over a declared number of samples, generated tokens, rollout/update time, KL estimate and degenerate-group rate.

SFT, DPO and GRPO retain separate validation criteria. The future checkpoint schema records metric name, direction and unrounded value: assistant NLL may select SFT; a preregistered held-out task metric may select DPO/GRPO with a base-retention constraint. Keep **one best artifact per run**; do not label reward as `val_loss`.

## 8. Notebook handoffs and acceptance ownership

Notebook existence is not a completion signal. Keep the completed notebooks frozen; future notebook implementation is a later task governed by these contracts.

| Existing future workflow | Required handoff before calling it usable |
| :--- | :--- |
| Phase 3 fresh/resume | Same resolved run plan, optimizer settings, effective batch, schedule and runtime on reload; separate benchmark cells and output identity. |
| Phase 4 fresh/resume/evaluate | Accepted architecture manifest and fixed evaluation windows. Current fresh/resume accumulation settings differ and must be reconciled in future work. |
| Phase 5 cache notebook | Read-only base loading, capacity checks, stage-specific timing and separately identified quantized derivatives. |
| Phase 6 fresh/resume | Explicit routing mode/statistics and matched dense control. Existing checkpoint tag is `phase6_deepseek_moe`, although the notebook directory is `phase6_sparse_moe`; record both instead of assuming they match. |
| Phase 7 SFT/DPO notebooks | Unpack model output, use the actual checkpoint interface through an adapter, eliminate DPO double shifting, and replace demonstration data before reporting quality. |
| Cross-model evaluation notebook | Group results by data/tokenizer/context/task/protocol; mark missing artifacts unavailable and report historical baseline measurements separately. |

Each phase closes with a small evidence bundle specified in the [experiment protocol](future_experiments.md), including failed hypotheses and deferred extensions. A capstone can be complete with documented inconclusive results; it cannot silently count missing implementations as validated.
