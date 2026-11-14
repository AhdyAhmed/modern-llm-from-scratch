# Experiment and Acceptance Protocol for Future Phases 3–7

> **Historical Audit Note (2026-10-24)**: This protocol was established on 2026-10-20 to govern future acceptance criteria. As of 2026-10-24, **Phases 3, 4, 5, 6, and Phase 7 Days 32, 33, and 34 (SFT, LoRA & DPO) have satisfied all acceptance gates and are EMPIRICALLY VALIDATED ON GPU**. See [`docs/roadmap.md`](roadmap.md) and [`README.md`](../README.md) for live telemetry and ground-truth checkpoint metadata.
>
> Status: **Phases 3–6 and Phase 7 (Days 32–34) Completed; Day 35 (GRPO Reasoning) Active**.

Use this protocol with the [future phase design](future_phase_design.md) and [roadmap](roadmap.md). It defines how implementations earn completion evidence.

## 1. Preserve the completed baseline

Phase 1 and Phase 2 are immutable reference records. Preserve their roadmap sections, notebooks, source behavior, data, checkpoints, observations, figures, and reported results. Future adapters and experiments use new identities and destinations; never reuse a completed phase tag or run its cleanup routines against completed artifacts.

The [saved Phase 2 metadata](../checkpoints/phase2_gpt2_baseline/best/best_meta.json) and [finished-run report](../logs/observations/phase2_gpt2_baseline.md) describe different points in one run:

| Record | Step | Tokens processed | Meaning |
| :--- | ---: | ---: | :--- |
| Best saved checkpoint | 13,000 | 212,992,000 | Selected weights; recorded validation NLL 1.3903. |
| Finished training run | 14,269 | 233,783,296 | Total completed work; the run report records final validation NLL 1.3916. |

The saved model uses vocabulary **50,257**, context **256**, **six layers**, width **384**, and **six query/six KV heads**. It has 30,018,816 parameters. Read its full configuration rather than substituting constructor defaults.

Historical measurements remain historical. A future benchmark of these read-only weights is a **new remeasurement** with its own runtime and evaluation protocol. A new training control is a **new baseline run**. Neither replaces the historical loss, throughput, token count, or completion record.

## 2. Evidence available today

“Present” below means code was found, not that the proposed experiment has passed.

| Area | Existing evidence | Gap before a controlled experiment |
| :--- | :--- | :--- |
| Training | [Trainer](../src/training/train.py) has AMP, accumulation, clipping and warmup/cosine scheduling; [optimizer](../src/training/optimizer.py) groups parameters. | Explicit precision/backend controls; fixed schedule horizon; exact training-plan restoration and overflow accounting. |
| Model variants | [attention](../src/model/attention.py), [normalization](../src/model/norms.py), [positions](../src/model/positional.py), and [FFNs](../src/model/ffn.py) contain several future components. | Integration, numerical/backward tests and controlled quality/performance results; available flags are not completion evidence. |
| Checkpoints | [CheckpointManager](../src/training/checkpoint.py) saves one best model with optimizer/scaler and metadata. | Full-precision metric selection, provenance, RNG/schedule state and transactional model/metadata consistency. |
| Measurements | [ExperimentObserver](../src/training/observer.py) reports aggregate elapsed time, tokens/sec, allocated peak memory and final loss. | Warmed step distributions, reserved memory, backend identity and separately timed evaluation/checkpoint overhead. |
| Notebooks | Future phase notebooks contain launchers and demonstrations. | Matched ablations and acceptance bundles. Phase 4 fresh/resume currently differ in accumulation; Phase 7 examples are not quality evidence. |

Current CUDA training already enables AMP; “Phase 2” does not imply FP32. The current tiled-attention test checks shape/NaNs, while existing cache parity covers a single appended token. Expanded gates below are future requirements.

## 3. Register an experiment before running it

Assign an immutable `run_id`, for example `p3_sdpa_seed17_20261020_a`; record a parent run/checkpoint hash when applicable. Every configuration change creates a new run identity except a faithful continuation of the same saved plan.

The resolved manifest must contain:

- Hypothesis, changed factor, control run, primary metric, selection direction and acceptable regression bound.
- Source commit plus a dirty-diff fingerprint when Git is available; otherwise a relative-path/SHA-256 source manifest (this checkout has no Git metadata). Also record model configuration, trainable/total parameter counts and initialization seed.
- Dataset revision/subset, split policy, tokenizer fingerprint, cache schema/hash, evaluation window IDs and template version where relevant.
- Microbatch, accumulation, sequence lengths, valid targets/update, total update/token horizon, warmup/decay and optimizer settings.
- Precision/scaler, attention implementation/backend policy, optimizer implementation, checkpointing/compilation flags and hardware/software inventory.
- Training/evaluation/sampling RNG policies, repetition count, wall-clock/token caps and stopping/continuation rules.
- Phase-specific settings such as cache capacity, quantization layout, expert widths/router mode, adapter targets or reward/verifier version.

For fixed-length single-device pretraining, `tokens_per_update = microbatch × context × accumulation`.

The baseline-sized example is `64 × 256 × 1 = 16,384` tokens/update; `16 × 256 × 4` matches that total. Equal update counts imply equal token budgets only when these factors and valid-target counts match.

For masked or variable-length batches, record input tokens and supervised target tokens separately. Normalize an accumulated loss using total valid targets, not an unweighted mean of unequal microbatch means.

## 4. Compute tiers and stopping rules

These are proposed default **caps**, not promised runtimes or mandatory expenditure. Allocate less when a decision is already clear. CPU work remains small; a Colab session is not a guarantee of GPU type or availability.

| Tier | Default cap | Purpose and exit |
| :--- | :--- | :--- |
| Smoke | 10 minutes; at most 20 training updates; tiny model/fixtures. | Shape, label/mask, finite-gradient and save/reload checks. Stop on correctness failure. |
| Pilot | 30 GPU minutes; at most 200 updates and 3.3M input tokens. | Establish stable batch/precision, throughput, memory and a cost estimate; use whichever cap is reached first. |
| Paired ablation | 2 GPU hours per run; at most 2,000 updates and 32.8M input tokens. | Compare one changed factor at an identical completed token budget; start with one paired seed. |
| Confirmation | 6 GPU hours per run; at most 14,269 baseline-sized updates or 233,783,296 input tokens. | Confirm shortlisted findings with three paired seeds when affordable; otherwise label a single-seed result preliminary. |

An update is an effective optimizer batch, not a microbatch. These pretraining token caps do not require spending the entire cap on SFT/DPO; select smaller task-specific valid-target budgets.

For a GRPO pilot, additionally cap each session at 32 prompts, group size 4, and 128 new tokens/completion: at most 16,384 generated tokens. Count retries, evaluation and discarded rollouts in actual cost, and retain the 30-minute pilot wall-clock cap.

Estimate duration from measured end-to-end tokens/sec plus startup/evaluation costs. A proposed 1B-token corpus is a data ceiling or later extension, never the default training requirement. Pin and budget a small FineWeb-Edu subset first.

Reserve time for final evaluation and checkpoint publication. If a runtime ends early, compare controls at the common achieved budget or report the comparison incomplete; do not extrapolate final quality.

Stop on nonfinite loss/gradients, invalid labels/cache state, persistent overflow or unmet memory limits. Record OOMs and numerical failures. A reduced batch, new precision or altered schedule starts a newly identified experiment.

## 5. Data identity and evaluation fairness

Verify the requested dataset name, revision, subset and tokenizer before cache reuse. Unknown names fail explicitly; they must never silently route to another corpus.

The future manifest records schema version, split names, token counts, token dtype/byte order, shard byte lengths and hashes, tokenizer files/hash, vocabulary/special IDs and source provenance. Validate target IDs against the logical vocabulary. Larger vocabularies require an adequate storage dtype rather than an implicit `uint16` assumption.

Hash the actual artifacts used; a readable manifest is not evidence that its shards are intact. Missing/corrupt identity fields require a separately named rebuild or migration. Do not rewrite completed-phase caches to satisfy the new schema.

Freeze a validation set of document/window IDs and target masks before comparing variants. Split and deduplicate documents or task families before constructing training examples. Keep a final evaluation set out of checkpoint selection.

Use a separate evaluation RNG or fixed window list. Evaluation cadence must not change the training sampler's random stream. Record the count of evaluated examples and valid targets.

Compute token-weighted NLL as `sum(valid_target_negative_log_probabilities) / count(valid_targets)` and perplexity as `exp(NLL)`. Report uncapped NLL; if exponentiation overflows, report that explicitly.

Compare perplexity only under the same tokenizer, data split, target positions, context/scoring policy and evaluation precision. Do not rank TinyStories against FineWeb-Edu, or different tokenizers, using one PPL column.

For long-context tests, use the same long documents and target positions; report position buckets, training context, inference limit and any extra training tokens. A larger RoPE table is not proof of better context use.

For SFT/DPO/GRPO, separately report task accuracy, invalid/truncated completions, response length and base-task retention. DPO pair metrics and rollout rewards do not substitute for held-out answer quality.

## 6. Paired experiments and numerical acceptance

Hold data order, initialization seed, optimizer schedule, effective batch, token budget and evaluation protocol fixed for a one-factor comparison. Compatible runtime variants start from identical state; architecture variants use paired seeds and disclose different shapes/parameter counts.

Start with seed 17 for pilots; proposed confirmation seeds are 17, 29 and 43. Report every seed, the mean and spread, and paired differences. Never select a favorable seed while hiding the others.

Predeclare numerical tolerances and quality budgets before inspecting the candidate. The examples below are **proposed starting thresholds**, not observations or universally valid guarantees:

| Check | Proposed acceptance |
| :--- | :--- |
| FP32 deterministic reference output/gradient parity | `atol=1e-5, rtol=1e-4`, dropout disabled, TF32 disabled; finite outputs/gradients required. |
| FP16 / BF16 reference comparison | Start with FP16 `atol=1e-3, rtol=1e-2`; BF16 `atol=1e-2, rtol=5e-2`; inspect max/relative error and loss delta separately. |
| Accumulation vs. equivalent large batch | Same token set/order and effective objective; compare gradients and one update in FP32 using the reference tolerance. |
| Native-context quality regression | For loss-preserving runtime changes, proposed maximum paired NLL increase 0.02 nats/token; report uncertainty and inconclusive cases. |
| Quantization/adaptation quality | Declare a task-specific limit before running; an example INT8 pilot budget is +0.05 NLL, with held-out task checks where applicable. |

Tolerances may need revision for tensor scale or backend behavior. Record the reason and a new protocol version; do not widen thresholds solely to make a failing candidate pass.

For stochastic/dropout-enabled runs, use distributional or repeated training checks; bitwise equality is not an AMP convergence criterion. Causality tests still require zero dependency on future tokens under the reference mask.

## 7. Runtime and performance reporting

Record GPU model/VRAM, CPU, OS, driver, CUDA, Python and PyTorch versions, power/runtime constraints when observable, and exact parameter/activation/optimizer/cache dtypes.

Report requested and actual attention/optimizer implementations. If backend execution cannot be verified, label it `SDPA / backend unverified`; calling SDPA or requesting a fused flag is insufficient evidence.

For supported profiles, exclude a declared warmup (default 20 steps) and measure at least 100 steady-state steps across three timing repetitions, subject to the tier cap. Shorter measurements must disclose their counts.

Synchronize CUDA at timing boundaries or use synchronized CUDA events. Report median and p95 step latency, measured tokens, repetitions, allocated/reserved peak memory and measurement interval.

Keep **training-only throughput** separate from **end-to-end throughput**. The latter includes loading, evaluation, checkpointing and startup; neither silently substitutes for the other.

Report compilation cold-start time, recompilations and steady-state time separately. Estimate the break-even step count before recommending compilation for short sessions.

Inference reports tokenization, prefill/TTFT, decode latency, total completion time and emitted tokens separately, using matched prompts, output lengths, batch, dtype and sampling. Include draft/verification overhead for speculation.

Cache/quantization measurements include scales, metadata, allocator slack and transient dequantization/expanded-KV buffers. Report serialized weight bytes separately from peak device memory.

Use MFU only with a stated FLOP estimator, parameter accounting, hardware peak and precision assumptions. Report it as an estimate; sparse active parameters are not automatically a valid FLOP count.

## 8. Best-only checkpoints and faithful continuation

Keep one accepted **best** artifact per future run. Resume starts at its saved step, which can precede the interrupted step; later unsaved updates are lost. Do not claim last-step recovery.

Persist schema version, run/plan fingerprints, model configuration, logical vocabulary, data/tokenizer identity, optimizer groups/state, schedule horizon/state, scaler state, RNG/sampler state, counters and routing/adapter state where applicable.

Record attempted updates, successful updates, processed input/valid-target tokens and AMP overflow skips separately. Future schedules advance on successful optimizer updates; overflow does not advance that schedule or update a MoE balancing controller. Processed-token accounting still includes skipped work.

Persist selection metric name, direction, **unrounded value**, validation protocol and winning step. Rounded display values must not control selection. SFT NLL and GRPO task reward require distinct selection policies.

A wall-clock pause preserves the original schedule and effective batch. A deliberate horizon extension or batch/precision change starts a new run with explicit parentage rather than masquerading as a faithful resume.

Use a transactional publication protocol for `best_model.pt` and `best_meta.json`; two independent renames are not an atomic pair. Stage both files with one checkpoint transaction ID, verify hashes and fsync where supported, then commit one manifest/pointer that references both verified members.

Readers load only a complete committed pair with matching IDs/hashes/schema. Preserve the prior committed best until the new commit succeeds; interrupted staging files are not eligible checkpoints. Temporary staging is allowed, but successful cleanup leaves one committed best, without permanent latest/history copies.

If the storage backend lacks reliable rename/commit semantics, specify and test its recovery protocol before using it. Test interruption before/after each publication boundary and mismatched/corrupt pairs.

Resume validation compares uninterrupted and resumed continuations **from the same saved point**, fixed next batches and restored RNG. Check LR sequence, next losses, optimizer/scaler counters and weights within the declared deterministic tolerance.

## 9. Future artifact bundle

Proposed destinations are `logs/experiments/<run_id>/` and `checkpoints/<run_id>/best/`; these are a future convention, not paths currently created by this protocol.

| Artifact | Required content |
| :--- | :--- |
| `run_manifest.json` | Immutable resolved plan, provenance, schema and parent identities. |
| `metrics.jsonl` | Versioned per-update/evaluation/timing records with units, counters and failure events. |
| `evaluation.json` | Fixed evaluation identity, valid-target counts, aggregate/per-seed results and task metrics. |
| `acceptance.md` | Hypothesis, control, checks, quality/performance tradeoff, limitations, pass/fail/defer decision and evidence links. |
| Best checkpoint bundle | Committed state, full-precision selection metadata and hashes; derivative exports identify their base. |

Write future metrics using a stable schema; do not mix incompatible CSV column layouts. Store seeds, failed runs and unsupported configurations alongside successful results.

## 10. Phase completion matrix

| Phase | Mandatory evidence before completion | Optional work remains separately labelled |
| :--- | :--- | :--- |
| 3: training dynamics | Fixed-plan resume and accumulation checks; precision/backend parity; stable pilot; repeated speed/memory comparison with a new baseline control. | Compile, activation checkpointing and vocabulary padding only when useful and validated. |
| 4: modern dense | One-factor architecture ablations, parameter/token budgets, chosen integrated model, fixed held-out evaluation and reproducible handoff. | Untied embeddings and long-context scaling are independent studies. |
| 5: inference | Multi-step and multi-token cache parity, actual GQA cases, capacity/reset isolation, stage timing, INT8 reference/serialization/quality checks. | INT4, paging, windowing and speculation each need their own correctness gate. |
| 6: MoE | Routing/gradient invariants, evaluation/recompute-safe controller state, load statistics and same-data dense control with explicit compute mismatch. | FineWeb-Edu scale-up, MLA and MTP are gated extensions. |
| 7: post-training | Correct labels/masks, real split data, tiny-set sanity, base retention, SFT/LoRA reload equivalence and DPO reference/scoring checks. | GRPO requires validated rollouts, verifier, nondegenerate reward signal and its own held-out task evidence. |

Completion means the declared core deliverables and evidence exist. An optimization may be rejected after a correct comparison; a research extension may be deferred. Missing implementations, smoke-only results and favorable anecdotes cannot be presented as a completed phase.
