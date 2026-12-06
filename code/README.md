# UCU AI 2026, HW4: grade-5 math word problems in Ukrainian with Gemma-3-4B / MamayLM-4B

Pipeline: prompting baselines → synthetic data + distillation from Qwen3-4B → LoRA SFT of MamayLM-4B →
evaluation and submission. Final answers on the leaderboard are produced only by (fine-tuned) MamayLM-4B
or Gemma-3-4B; the model writes Python code, and we execute it (tool use).

## Code layout (this `code/` folder)

The report itself is `report.md` in the repository root (published via GitHub Pages).

| Path | Content |
|---|---|
| `notebooks/01_prompting.ipynb` | Gemma vs MamayLM, 6 prompting strategies, per-skill accuracy, error analysis, baseline submission |
| `notebooks/02_teacher_data.ipynb` | synthetic problems + Qwen3-4B teacher solutions, filtered by execution (rejection sampling) |
| `notebooks/03_finetune_lora.ipynb` | LoRA SFT of MamayLM-4B with Unsloth (4-bit), push adapter + merged weights to Hugging Face |
| `notebooks/04_eval_submit.ipynb` | evaluation of the fine-tuned model, comparison with prompting, final submissions |
| `src/hw4common.py` | data loading, fixed validation split, prompts, answer normalisation, code execution, evaluation |
| `src/worker.py` | generation process (vLLM, with an optional transformers fallback) |
| `src/synth.py` | our own synthetic problem generators for all 29 skills |
| `build.py` | rebuilds `notebooks/` from `src/` (`python build.py`; each notebook embeds the source files via `%%writefile`) |

Model prompts and synthetic problems are in Ukrainian on purpose, because the task is in Ukrainian.

## How to run on Kaggle

One-time setup:
1. On Hugging Face, accept the licence of `google/gemma-3-4b-it` and create an access token with **write** permission.
2. On Kaggle, add the token as a secret named `HF_TOKEN` (*Add-ons → Secrets*) and enable it in each notebook.
   Phone verification is required for GPU and Internet access.

For each notebook: *File → Import Notebook*, attach the inputs listed below with *Add Input*,
set the accelerator and turn Internet on, then *Save Version → Save & Run All* so the outputs are kept.

| # | Accelerator | Inputs | Main outputs |
|---|---|---|---|
| 01 | GPU T4 x2 | competition data | `val_ids.json`, `results/`, `submission_base.csv` |
| 02 | GPU T4 x2 | competition data, output of 01 | `sft_data.jsonl`, `sft_stats.json` |
| 03 | GPU T4 | competition data, output of 02 | HF repos `<user>/MamayLM-4B-ucu-math` and `<user>/MamayLM-4B-ucu-math-lora` |
| 04 | GPU T4 x2 | competition data, output of 01 | `submission.csv`, `submission_alt.csv`, `results/all_results.csv`, `results_table.md` |

Environment variables (set them in a cell before importing `hw4common`):
- `HW4_BACKEND` = `auto` (default: vLLM, then transformers) | `vllm` | `hf`.

**Note on vLLM and Gemma 3 on T4.** vLLM forbids float16 for Gemma 3 and T4 has no bfloat16, so Gemma must run in
float32. On Kaggle (vLLM 0.34) the float32 attention kernels need more shared memory than a T4 SM has (80–84 KB vs 64 KB),
so `worker.py` tries one workaround (eager FlexAttention) and otherwise falls back to transformers in float32,
split across both GPUs. The Qwen3 teacher runs on vLLM in float16. Self-consistency on the full test set is only run
when vLLM works.
- `HW4_FORCE=1` ignores cached generations.

The full generation log of every run is saved to `gen/worker_<backend>.log` in the notebook output.

## Key design decisions

- **Fixed validation split.** 20% of `train.csv`, stratified by skill, seed 42 (`val_ids.json`). All comparisons,
  prompt choices and checkpoint choices use only this split; the test set is never used for tuning.
- **Answer format rule.** Verified on all 1526 train rows: if the statement contains a decimal number (e.g. `8,586`),
  a non-integer answer is written as a decimal; otherwise as a reduced fraction (`926 : 1000` → `463/500`).
  `to_canonical` only formats the number produced by the model; it never computes answers.
- **Tool use.** The model writes Python with `fractions.Fraction`; we run it in a separate process with a timeout.
  This removes most arithmetic errors, which are the main weakness of the Gemma models on this task.
- **Precision on T4.** T4 has no bfloat16 and Gemma 3 can overflow in float16, so generation runs in float32
  with tensor parallelism over 2× T4, and every run checks for empty outputs. Training uses Unsloth.
- **Distillation data.** Qwen3-4B (allowed as a teacher only) writes solutions for the train part and for our synthetic
  problems; only solutions whose code returns the known correct answer and whose plan is in Ukrainian are kept.
  Synthetic problems that coincide with any test or val statement are dropped.

## Credits

- Unsloth (Gemma 3 fine-tuning recipe), vLLM, Hugging Face `transformers`, `trl`, `datasets`.
- Teacher model: Qwen/Qwen3-4B. Base models: google/gemma-3-4b-it, INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0.
- Parts of the code were written with the help of an AI assistant (Claude); all experiments were run and analysed by the author.
