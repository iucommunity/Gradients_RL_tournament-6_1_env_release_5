# GOD-ENV-PvP

A reinforcement learning framework for training large language models (LLMs) as agents in two-player competitive game environments using **Group Relative Policy Optimization (GRPO)**, with optional Supervised Fine-Tuning (SFT) warm-up.

---

## Overview

GOD-ENV-PvP trains instruction-tuned LLMs (1B–7B parameters) to play turn-based imperfect-information games against rule-based opponents (uniform-random or MCTS). The model learns to produce a single legal action ID per turn through a reward signal derived from game outcome. Parameter-efficient fine-tuning via **LoRA** (r=16, α=32, dropout=0.05, all-linear target modules) is applied throughout.

The framework targets the [Gradients-On-Demand (GOD)](https://github.com/gradients-ai/G.O.D/) platform but can be run locally in test mode.

---

## Supported Environments

| Environment   | Backend   | Description                                       |
|---------------|-----------|---------------------------------------------------|
| `gin_rummy`   | OpenSpiel | Two-player card game with draw and discard phases |
| `leduc_poker` | OpenSpiel | Simplified poker with two betting rounds          |
| `liars_dice`  | OpenSpiel | Bluffing dice game with probabilistic reasoning   |

Each environment provides a **room** (stateful game instance), a **rollout function** (prompt construction + generation), and a **reward function** (action validity + LLM-judged strategy scoring). Multiple environments can be activated simultaneously via `--dataset-type`.

---

## Training Pipeline

Two stages are supported, selectable via `--stage` (default: `sft_then_grpo`):

```
sft_then_grpo   →   SFT (format alignment)  →  GRPO (policy optimization)
grpo            →   GRPO only
```

### SFT Stage
- Teaches models to output a single numeric action ID.
- Uses `trl.SFTTrainer` with loss masked to assistant target tokens only.
- Stopped early by `AccuracyThresholdCallback` (threshold=0.96, patience=50).
- The LoRA adapter is retained in-memory for the downstream GRPO stage — no checkpoint round-trip.

**SFT hyperparameters by model size:**

| Size | Batch Size | Epochs | Learning Rate | Max Length |
|------|-----------|--------|--------------|------------|
| 1B   | 8         | 2      | 5e-5         | 1024       |
| 2B   | 4         | 2      | 5e-5         | 1024       |
| 3B   | 2         | 2      | 4e-5         | 1024       |
| 4B   | 2         | 2      | 3e-5         | 1024       |
| 5B   | 2         | 2      | 3e-5         | 1024       |
| 6B   | 2         | 2      | 2e-5         | 1024       |
| 7B   | 1         | 2      | 1e-5         | 1024       |

### GRPO Stage
- Uses `trl.GRPOTrainer` with a custom rollout and reward function.
- Each step samples `num_generations` completions per prompt; rewards are computed relative to the group mean.
- One generation per batch is prompted with a strategy hint; the rest receive a plain game-state prompt (ablation signal).

**GRPO hyperparameters by model size (default / test mode):**

| Size | Batch Size | Generations | Steps | Saving Steps | LR    |
|------|-----------|-------------|-------|-------------|-------|
| 1B   | 4 / 4     | 8 / 8       | 3000  | 10          | 1e-5  |
| 2B   | 4 / 2     | 8 / 8       | 3000  | 10          | 1e-5  |
| 3B   | 2 / 2     | 8 / 4       | 3000  | 10          | 1e-5  |
| 4B   | 2 / 2     | 4 / 2       | 3000  | 10          | 1e-5  |
| 5B   | 2 / 2     | 4 / 2       | 3000  | 10          | 1e-5  |
| 6B   | 2 / 1     | 3 / 2       | 3000  | 10          | 1e-5  |
| 7B   | 2 / 1     | 2 / 2       | 3000  | 10          | 1e-5  |

All sizes use `num_token=512`, `top_k=50`, `top_p=0.95`, `temperature=0.7`, `repetition_penalty=1`.

---

## LLM-Based Reward Calculation

> **Feature introduced in this branch.** Rewards are computed by a language model acting as a reward judge rather than by sparse terminal game outcomes.

### Motivation

Standard RL in game environments uses a sparse reward: `+1` for a win, `-1` for a loss, available only at game termination. For long games like Gin Rummy (40–100+ turns), this signal is too delayed to drive fast policy improvement. This branch replaces that sparse signal with a **dense, strategy-aware reward** by prompting a language model to evaluate each candidate action against the full game state and strategy guidelines.

### How It Works

1. **Prompt construction** — The game room builds a reward-judge prompt containing:
   - Full game rules and strategy guidelines for the environment.
   - Both players' observation strings (all information visible to each side).
   - The list of legal actions with their human-readable descriptions.
   - The candidate action strings to be evaluated.

2. **LLM inference** — The prompt is sent to the model via `src/observation/server.generate()`, which runs a batched `model.generate()` call. A `ModelManager` singleton caches loaded models to avoid redundant loading when multiple rooms share the same base model.

3. **Output parsing** — The model is asked to respond with a brief chain-of-thought followed by a JSON block:
   ```json
   {
     "rewards": {
       "action_id_1": 0.8,
       "action_id_2": -0.5
     }
   }
   ```
   `_extract_rewards()` strips markdown fences and extracts the JSON object via regex.

4. **Reward normalization** — Extracted float values are clamped to `[-1.0, 1.0]`. Any action that is missing from the JSON output or fails the legality check via `check_action()` is assigned `-1.0`.

5. **Room stepping** — After rewards are collected, the action with the highest reward is selected to advance the game state. If that reward is negative, the step is skipped and the game room is not mutated.

### Reward Signal Semantics

| Value  | Meaning                                          |
|--------|--------------------------------------------------|
| `1.0`  | Best possible action in the current game state   |
| `0.0`  | Neutral / fallback on unexpected error           |
| `-0.5` | Legal but suboptimal action                      |
| `-1.0` | Invalid action or explicitly worst choice        |

### Thinking Token Budget

The `ThinkingTokenBudgetProcessor` (`src/grpo/processors/thinking_token_budget.py`) controls chain-of-thought length during judge inference:

- In the last 5% of the token budget, it soft-nudges the model toward closing the `</think>` tag.
- At the hard limit, it forces `</think>` and stops thinking output.
- Setting `max_thinking_tokens=0` disables chain-of-thought entirely.

This prevents runaway reasoning chains from dominating inference latency.

### Observation Server (`src/grpo/observation/server.py`)

`generate()` accepts a pre-loaded `(model, tokenizer)` pair (used during GRPO, where the trainer's model is reused). `ModelManager` loads the model on first access and caches it for subsequent calls.

Generation parameters (temperature, top-k, top-p, max new tokens) are pulled from the per-model config table in `src/config/model.py`.

---

## Architecture

```
main.py
├── src/
│   ├── config/
│   │   ├── model.py        # Per-size hyperparameter tables (1B–7B), default + test profiles
│   │   └── sft.py          # SFT config + SUPPORTED_ENV_MODELS allowlist
│   ├── grpo/
│   │   ├── rooms/
│   │   │   ├── base.py         # BaseRoom interface (reset, get_prompt, calc_rewards, step)
│   │   │   ├── gin_rummy.py    # Gin Rummy room with LLM reward
│   │   │   ├── leduc_poker.py  # Leduc Poker room with LLM reward
│   │   │   ├── liars_dice.py   # Liar's Dice room with LLM reward
│   │   │   └── registry.py     # Environment name → class mapping
│   │   ├── observation/
│   │   │   └── server.py       # ModelManager + generate() for reward inference
│   │   ├── processors/
│   │   │   └── thinking_token_budget.py  # Chain-of-thought token cap
│   │   ├── callbacks/
│   │   │   └── submission.py   # Checkpoint export callback
│   │   ├── dataset.py          # GRPO dataset builder
│   │   ├── environment.py      # Wires rooms, dataset, rollout, reward
│   │   ├── rollout_func.py     # Tokenization, generation, left-padding
│   │   └── reward_func.py      # Orchestrates calc_rewards() across rooms
│   ├── sft/
│   │   ├── common.py           # Shared data processing utilities
│   │   ├── constants.py        # Shared SFT constants
│   │   └── callbacks/
│   │       └── accuracy_threshould.py  # Early-stop callback
│   └── utils/
│       └── model_loader.py     # HuggingFace download + LoRA wrapping
└── dockerfiles/
    └── standalone-text-trainer.dockerfile
```

---

## Supported Models

The official allowlist of base checkpoints supported for tournament training:

- `Qwen/Qwen2-7B-Instruct`
- `Qwen/Qwen2.5-3B-Instruct`
- `Qwen/Qwen2.5-7B-Instruct`
- `Qwen/Qwen3-4B-Instruct-2507`
- `unsloth/Llama-3.2-3B-Instruct`
- `mistralai/Mistral-7B-Instruct-v0.3`
- `mistralai/Mistral-7B-Instruct-v0.2`
- `NousResearch/Hermes-3-Llama-3.2-3B`
- `codellama/CodeLlama-7b-Instruct-hf`

Models not on this list will trigger a warning but will still run if their name contains a recognizable size suffix (e.g. `3b`, `7b`). Model hyperparameters are scaled automatically by parameter count via `src/config/model.py`.

---

## Installation

```bash
pip install -r requirements.txt
```

For GPU training, also install:
```bash
pip install flash-attn==2.8.3 --no-build-isolation
```

Or use the provided Dockerfile (based on `runpod/pytorch`):
```bash
docker build -f dockerfiles/standalone-text-trainer.dockerfile -t god-env-pvp .
```

Key pinned versions: `torch==2.10.0`, `trl==1.4.0`, `transformers==4.57.6`, `peft==0.19.1`, `accelerate==1.13.0`, `open-spiel==1.6.13`.

---

## Usage

**GRPO only:**
```bash
python main.py \
  --task-id my_run \
  --model Qwen/Qwen2.5-3B-Instruct \
  --dataset dummy \
  --dataset-type '{"environment_names": ["leduc_poker"]}' \
  --task-type EnvTask \
  --hours-to-complete 4 \
  --expected-repo-name my_submission \
  --stage grpo
```

**Multi-environment GRPO:**
```bash
python main.py \
  --dataset-type '{"environment_names": ["gin_rummy", "liars_dice", "leduc_poker"]}' \
  ...
```

**With SFT warm-up:**
```bash
python main.py \
  --model Qwen/Qwen2.5-3B-Instruct \
  --stage sft_then_grpo \
  ...
```

**Test mode (local iteration):**
```bash
python main.py --test-mode ...
```

**Via shell wrapper:**
```bash
bash main.sh --task-id my_run --model Qwen/Qwen2.5-3B-Instruct ...
```

### All CLI Flags

| Flag | Required | Default | Description |
|------|----------|---------|-------------|
| `--task-id` | ✓ | — | Task identifier used for checkpoint paths and W&B run naming |
| `--model` | ✓ | — | HuggingFace model ID |
| `--dataset` | ✓ | — | Dataset path or HF dataset name |
| `--dataset-type` | ✓ | — | JSON string with `environment_names` list, e.g. `'{"environment_names": ["gin_rummy"]}'` |
| `--task-type` | ✓ | — | One of `InstructTextTask`, `DpoTask`, `GrpoTask`, `ChatTask`, `EnvTask` |
| `--hours-to-complete` | ✓ | — | Hours budget; training stops 15 min before deadline |
| `--expected-repo-name` | ✓ | — | Submission repository name |
| `--stage` | | `sft_then_grpo` | `grpo` or `sft_then_grpo` |
| `--file-format` | | `s3` | One of `csv`, `json`, `hf`, `s3` |
| `--wandb-mode` | | `offline` | `offline`, `online`, or `disabled` |
| `--wandb-project` | | `None` | W&B project name (auto-set to `Gradients-On-Demand` if `--wandb-mode online` and omitted) |
| `--wandb-entity` | | `None` | W&B entity/team name |
| `--test-mode` | | `False` | Reduced batch sizes; local cache/checkpoint paths |
| `--max-data-size` | | `-1` | Max training samples (unlimited if -1) |
| `--max-steps` | | `-1` | Max training steps override |
| `--min-steps` | | `100` | Min steps before early stopping |
| `--retries` | | `5` | Number of retry attempts |
| `--reg-ratio` | | `1.0` | Regularisation ratio |

### Environment Variables

| Variable | Description |
|----------|-------------|
| `WANDB_API_KEY` | Required when `--wandb-mode online` |
| `BASELINE_STATS_PATH` | Optional path to a JSON file with baseline stats logged at startup |

---

## Key Design Decisions

- **LoRA (r=16, α=32, dropout=0.05)** applied to all linear layers; base model weights are frozen.
- **Left-padding** is used during generation to support batched inference with variable-length prompts.
- **Strategy injection**: one generation per group receives a detailed strategy prompt, acting as a guided exploration signal within the GRPO batch.
- **In-memory SFT→GRPO handoff**: when running `sft_then_grpo`, the LoRA adapter is passed directly to the GRPO stage without saving/reloading a checkpoint.
- **LLM-based reward**: rewards are computed by a language model acting as a judge. The model evaluates candidate actions against full game state and strategy guidelines, returning structured float scores in `[-1.0, 1.0]`. This replaces a sparse `+1 / ≤0` signal with a dense, strategy-aware reward landscape.
- **Reward robustness**: malformed or missing model outputs fall back to `0.0`; illegal actions are hard-clamped to `-1.0` regardless of judge output.
- **Multi-environment rooms**: when multiple environments are selected, each active environment gets 2 room instances; inactive environments get 1. Rooms are round-robin'd across the GRPO batch.
- **Time-bounded training**: `SubmissionCallback` exports a checkpoint to `SUBMISSION_DIR` at each saving step if the deadline is approaching (cutoff = `hours_to_complete − 1h 15m`).

---

## Dependencies

Core: `torch`, `transformers`, `trl`, `peft`, `accelerate`, `open-spiel`, `wandb`, `fastapi`, `uvicorn`, `gradio`

See `requirements.txt` for pinned versions.

---

## License

See `LICENSE.md`.
