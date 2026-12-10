# Duopra Training Guide

Training pipeline for [Duopra: From Full-Duplex Conversation to Full-Duplex Agency](https://arxiv.org/abs/2611.25773). For real-time inference and deployment, see the root repository.

The training workflow consists of three stages on top of the [Realtime-Venus-Audio](https://huggingface.co/inclusionAI/Realtime-Venus) base model:
1. **Stage 1 — Protocol SFT**: Supervised fine-tuning of the thinker layers and final normalization on 1-second full-duplex session captures.
2. **Stage 2 — Full-Duplex RL (Dr. GRPO)**: On-policy reinforcement learning with LoRA adapters (`2a` core tool/control curriculum followed by `2b` multi-step and recovery families).
3. **Stage 3 — Projector Repair**: Training the 3.74M-parameter semantic projector (`4096 -> 768 -> 768`) with directional cosine alignment and L2-SP regularization to preserve speech conditioning.

---

## 1. Environment & Configuration

Run all commands from the `train/` directory:

```bash
cd train
pip install -r requirements.txt
export DUOPRA_MODEL_PATH=/path/to/Realtime-Venus-Audio
```

The model directory must contain its custom modelling code, configuration, weights and reference audio. The default reference WAV is `assets/HT_ref_audio.wav` inside that directory; use `--set model.reference_audio=/path/to/reference.wav` if it is stored elsewhere.

All model, runtime, protocol, data, and stage hyperparameters are managed in [`config.yaml`](config.yaml):
- **Environment expansion**: String values support `${VAR:-default}` syntax (for example `model.path` reads `DUOPRA_MODEL_PATH`).
- **Device selection**: `runtime.device_string` selects the torch device (`cuda` by default). Set `runtime.visible_devices` or pre-export `CUDA_VISIBLE_DEVICES` to choose the accelerator.
- **CLI overrides**: The `prepare_*` and `train_*` scripts accept `--config <path>` and repeatable `--set section.key=value` overrides (values are parsed as JSON when valid, or strings otherwise). Unknown or removed keys fail at startup rather than being silently ignored.
- **Resume identity**: Model, data and training hyperparameters are fingerprinted. Use a fresh output directory after changing a training recipe or task dataset; output paths themselves do not affect identity.

---

## 2. Data Preparation & Frontend Captures

The repository includes a self-contained sample dataset under `data/sample/` (`sessions.parquet`, `tasks.parquet`, `task_audio.parquet`, `tools.json`, and `environments.json`).

### 2.1 Building Frozen Frontend Captures

Stage 1 and Stage 3 operate on causal input embeddings captured from the frozen audio frontend so that audio waveforms do not need to be re-encoded at every training step:

```bash
python scripts/prepare_captures.py --config config.yaml
```

Options:
- `--out <dir>`: Output directory for `<session_id>.pt` files and `index.json` (defaults to `runs/captures`, the value of `data.captures`).
- `--limit <N>`: Capture only the first `N` sessions.
- `--overwrite`: Recompute captures even if cached files already exist.

### 2.2 Extracting Custom Data Subsets (Optional)

When working with a full packed corpus index or task pool, use the data extraction utilities to build custom training splits:

```bash
# Extract Stage-1 sessions preserving language (70% zh) and role (60% task-oriented) ratios
python scripts/make_sample_data.py \
  --index /path/to/DATA_INDEX.parquet \
  --out data/sessions.parquet --train 12800 --valid 4711

# Extract self-contained Stage-2 tasks, audio slices, tool schemas, and sandbox worlds
python scripts/make_sample_tasks.py \
  --tasks /path/to/train.parquet \
  --registry /path/to/registry.json \
  --environments /path/to/ENVIRONMENTS.json \
  --out data/tasks.parquet --count 20
```

For deterministic task selection, repeat `--bucket-cases <manifest.json>` together with `--enabled <indices.json>`. The bundled `bucket_*.json` manifests are also inputs to the offline contract tests.

---

## 3. Stage 1: Protocol SFT

Stage 1 trains `llm.model.layers` and `llm.model.norm` in FP32 while keeping the input embeddings, LM head, audio encoder, talker, and vocoder frozen. Supervision weights public text, private tool actions, and duplex control tokens equally, averaging token loss within each session before averaging across the batch.

```bash
python scripts/train_stage1.py --config config.yaml
```

Key configuration keys under `stage1:` in [`config.yaml`](config.yaml):
- `batch_sessions` (`32`) and `total_updates` (`400`): Effective batch size and total optimization steps.
- `peak_lr` (`2.0e-6`), `min_lr` (`2.0e-7`), `warmup_fraction` (`0.05`): Cosine learning-rate schedule with linear warmup.
- `optimizer.device` (`cpu` | `gpu`): Keeping FP32 AdamW moments on `cpu` reduces accelerator memory usage during full-parameter thinker updates.
- `save_every` / `eval_every` (`100`): Checkpoint and validation intervals.
- `output` (`runs/stage1`): Output directory containing `checkpoint.pt`, `SCOPE.json`, `metrics.jsonl`, and `validation.jsonl`.

CLI flags:
- `--max-updates <N>`: Stop after `N` optimizer updates.
- `--no-resume`: Start fresh instead of resuming from an existing `checkpoint.pt`.

---

## 4. Stage 2: Full-Duplex RL (Dr. GRPO)

Stage 2 injects LoRA adapters (`rank=32`, `alpha=32`) onto the thinker attention and MLP projections and optimizes them with Dr. GRPO over groups of `G=8` on-policy rollouts per task.

### 4.1 Running Phase 2a and Phase 2b

Phase `2a` trains on core tool-use and duplex control scenes starting from the Stage-1 checkpoint. Phase `2b` initializes from the trained `2a` LoRA adapter (while keeping the Stage-1 checkpoint as the KL reference) and mixes 45% multi-step/recovery families with 55% `2a` replay:

```bash
# Phase 2a
python scripts/train_stage2.py \
  --init-from runs/stage1/checkpoint.pt \
  --set stage2.phase=2a \
  --judge-endpoint "$JUDGE_URL" --judge-model "$JUDGE_MODEL"

# Phase 2b (initializes weights from 2a adapter, resets Adam moments)
python scripts/train_stage2.py \
  --init-from runs/stage1/checkpoint.pt \
  --phase-init runs/stage2/2a/lora.pt \
  --set stage2.phase=2b \
  --judge-endpoint "$JUDGE_URL" --judge-model "$JUDGE_MODEL" \
  --backend-endpoint "$BACKEND_URL" --backend-model "$BACKEND_MODEL"
```

### 4.2 Rule-First Evidence & LLM Judge Fallback

Rollout scoring uses a unified two-step evaluation pipeline:
1. **Deterministic sandbox & rule checks first**: Tool calls, argument schemas, multi-step dependencies, conditional branches, transient service failures, exact single-field readouts, clarification questions, STOP latency, and backchannel continuation windows are verified directly from sandbox execution records and deterministic patterns.
2. **LLM Judge fallback (`stage2.judge_fallback: true`)**: Only when a spoken claim cannot be decided by deterministic rules is it routed to the OpenAI-compatible judge endpoint (`--judge-endpoint`, `--judge-model` or `stage2.judge` in `config.yaml`, with the API key read from `stage2.judge.api_key_env`, default `DEEPSEEK_API_KEY`). Judge and backend endpoints are optional: when omitted, only deterministic rules are used and undecided claims remain unscored rather than being treated as negative examples.

### 4.3 Memory & Rollout Controls

- `stage2.replay_query_block` (`256`): Tiles causal SDPA queries during learner and reference log-probability recomputation to bound peak attention memory on long trajectories without truncating context (set to `0` to disable tiling).
- `stage2.rollout_max_units`: Optional cap on episode length in 1-second units.

---

## 5. Stage 3: Semantic Projector Repair

Stage 3 caches the base thinker's normalized projector directions $u^0$ and the post-RL thinker's hidden states $h^{\text{RL}}$ at identical spoken-token positions, then optimizes only `tts.projector_semantic`:

```bash
# 1. Cache paired (h^RL, u^0) features using the Stage-1 checkpoint and bound Stage-2b adapter
python scripts/prepare_stage3_features.py \
  --student-checkpoint runs/stage1/checkpoint.pt \
  --rl-adapter runs/stage2/2b/lora.pt \
  --out runs/stage3_features

# 2. Train the semantic projector
python scripts/train_stage3.py \
  --set stage3.features=runs/stage3_features \
  --set stage3.output=runs/stage3
```

Key configuration keys under `stage3:` in [`config.yaml`](config.yaml):
- `l2_sp_lambda` (`0.01`): Weight on the summed L2-SP parameter anchor penalty $\|\phi - \phi_0\|_2^2$.
- `chinese_token_share` (`0.525`) and `long_token_share` (`0.45`): Target token-mass marginals balanced via iterative proportional fitting.
- `batch_tokens` (`8192`) and `total_updates` (`450`): Token batch size and number of updates.
- Outputs are written to `runs/stage3/checkpoint.pt` and `runs/stage3/best_projector.pt`.

---

## 6. Offline Unit Tests

To run the CPU unit test suite (covering configuration validation, session/token samplers, offload AdamW, tiled causal SDPA replay, Dr. GRPO objective, LoRA injection, sandbox tool execution, and evidence/reward contracts):

```bash
python -m unittest discover -s tests -v
```
