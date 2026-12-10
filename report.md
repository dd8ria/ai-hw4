---
title: Homework 4 - Grade-5 Math Word Problems in Ukrainian with Gemma-3-4B and MamayLM-4B
author: Daryna Nychyporuk
course: Artificial Intelligence
date: 2026-12-06
---

**Kaggle public leaderboard:** 0.99438 (best) · **private leaderboard:** available after the competition closes ·
**Model:** [dd8ria/MamayLM-4B-ucu-math](https://huggingface.co/dd8ria/MamayLM-4B-ucu-math) (merged),
[dd8ria/MamayLM-4B-ucu-math-lora](https://huggingface.co/dd8ria/MamayLM-4B-ucu-math-lora) (adapter)

## 1 Methodology and motivation

### 1.1 Problem statement

The test set has 3,561 grade-5 problems in Ukrainian, covering 29 skills: arithmetic, decimals and fractions, divisibility,
rounding, equations, units, geometry, percentages and word problems. The organisers' reference is 81-84 % for CoT prompting.
The Gemma models are weak at arithmetic but usually understand the problem. We therefore let the model write code that we
execute, compare prompting strategies on both models, and then distil a teacher into MamayLM. Run keys match
`code/notebooks` and `results/`.

### 1.2 Data and answer format

1,526 labelled problems (≈ 53 per skill) come with hints and `typical_errors`. Three properties drive the later decisions:

1. **Exact-match metric:** a correct number in the wrong format (`0.5` instead of `1/2`) counts as wrong.
2. **Format rule:** across all train rows, a non-integer answer is a decimal if the statement contains a decimal
   (136 / 136 cases), and otherwise a reduced fraction (24 / 24 cases). For example, `926 : 1000` gives `463/500`, not
   `0.926`. Our post-processing only formats the model's number and never computes it. Applied to the gold answers, it
   reproduces 1,526 / 1,526 of them.
3. **Regular templates:** problems within a skill differ mostly in their numbers, so synthetic problems of the same kind
   can be generated with verified answers.

### 1.3 Validation design

1. **Split:** 20 % of `train.csv`, stratified by skill (306 problems, seed 42, `val_ids.json`). All comparisons, prompt
   choices and checkpoints use this split; the test set is never used for tuning.
2. **Metric:** exact match after canonical formatting, i.e. the competition metric.
3. **Decoding:** greedy. Self-consistency (SC5) uses 5 samples at T = 0.7 and a majority vote.
4. **Tool use:** the model writes a plan and Python code that sets `answer`. The code runs in a separate process with a
   6 s timeout, and `fractions.Fraction` keeps the arithmetic exact.

## 2 Results and analysis

### 2.1 Prompting: Gemma-3-4B vs MamayLM-4B

**Table 1:** Prompting strategies on the validation split (accuracy, %)

| Run | Strategy | Gemma-3-4B | MamayLM-4B |
|---|---|---|---|
| `zero_shot` | answer only | 68.6 | 71.9 |
| `cot` | step by step, `Відповідь: <число>` | 85.3 | 82.0 |
| `few_shot_cot` | CoT + 3 train examples of the same skill | 88.2 | 83.3 |
| `tool` | plan + Python code, executed | 58.5 | 59.5 |
| `tool_few_shot` | tool + 4 hand-written examples | 88.6 | 91.2 |
| `tool_few_shot_sc5` | tool + examples, SC5 | 89.2 | **93.8** |

**CoT vs code.** Gemma is better with CoT, while MamayLM is better whenever it writes code. Our CoT results agree with the
organisers' reference. **Tool use without examples** is worse than zero-shot (≈ 59 %). With four examples it becomes the
best strategy for both models: the models can write the code, but they do not follow the "plan + code + `answer`" format
on their own. **SC5** adds +0.6 points for Gemma and +2.6 for MamayLM.

**Error analysis.** We matched wrong predictions with `typical_errors`.
- **CoT:** typical student mistakes explain only 5 / 45 errors for Gemma and 8 / 55 for MamayLM. MamayLM's matches include
  reading fraction digits as integers (3) and tenths as hundredths (2). The other CoT errors are arithmetic slips.
- **Tool use:** arithmetic errors disappear. The remaining errors are **misreadings of the task**, e.g. reducing 12/48
  before taking the GCD (answer 1 instead of 12), returning the whole mixed number for "the fractional part of 79/9",
  a wrong volume formula, or 1 t = 100 ц.
- **Failure modes of the format:** Gemma produced no runnable code for 12 / 306 problems, and after the few-shot examples
  the model sometimes kept generating new "Задача: …" blocks.
- **Weakest skills** for the best prompting run: F-MIXED 57 %, P-PCT 67 %, F-REDUCE and U-MASS 73 %, N-ROUND 75 %.

### 2.2 Fine-tuning: distillation from Qwen3-4B

**Data.** Our own generators produce 100 problems per skill, and each generator computes its answer exactly. Problems whose
statement coincides with a test or validation statement are dropped. The pool has 4,120 problems: 2,900 synthetic plus
1,220 train. The teacher **Qwen3-4B** (no thinking; used only as a teacher) writes 4 tool-use solutions per problem at
T = 0.7 with the few-shot prompt. We keep one solution per problem whose executed code returns the gold answer and whose
plan is in Ukrainian.

**Teacher quality.** The teacher scores 98.0 % on validation, and 4,056 / 4,120 problems keep a solution (2,851 synthetic,
1,205 train). The hardest skills for the teacher are F-MIXED (69 % kept) and N-DIVREM (94 %).

**Training.** We fine-tune MamayLM-4B with LoRA SFT in Unsloth, 4-bit. The user prompt is the tool prompt *without*
examples, and the loss is computed on responses only.
- LoRA: r = 16, α = 16, learning rate 2e-4, 2 epochs, effective batch 16.
- 508 steps in 61 min on one T4.
- Training loss falls from 0.55 to 0.05 (Figure 3).

**Table 2:** Fine-tuned model vs the best prompting result

| Run | Model | Val, % | Public LB |
|---|---|---|---|
| `mamay_tool_few_shot` | MamayLM, tool + examples | 91.2 | 0.90074 |
| `mamay_tool_few_shot_sc5` | MamayLM, tool + examples, SC5 | 93.8 | — |
| `ft_tool` | MamayLM + LoRA, tool, greedy | **98.7** | **0.99438** |
| `ft_tool_sc5` | MamayLM + LoRA, tool, SC5 | **99.7** | — |

**Effect.** Fine-tuning adds +5.9 points on validation and +9.4 on the public leaderboard. It closes every weak skill from
Section 2.1: F-MIXED goes from 57 to 100 %, P-PCT from 67 to 100 %, and so on. The only drop is N-DIVREM, from 100 to 92 %,
which is one problem (Figure 2).

**Holdout vs public.** The synthetic problems follow the same templates as the validation set, so the validation gain could
be optimistic. However, the public score of the greedy model (0.994 vs 0.987 on validation) shows no gap. The fine-tuned
model also needs no examples in the prompt.

![](images/strategies.png)
**Figure 1:** Validation accuracy of all prompting strategies and the fine-tuned model (axis starts at 50 %).

![](images/per_skill.png)
**Figure 2:** Skills where the best prompting run and the fine-tuned model differ; the other 21 skills are 100 % for both.

![](images/train_loss.png)
**Figure 3:** Training loss of the LoRA SFT (2 epochs, 508 steps).

### 2.3 Unsuccessful attempts

- **vLLM for Gemma 3 on T4.** vLLM forbids float16 for Gemma 3 (overflow), and the T4 has no bfloat16, so the model must
  run in float32.
  - In float32 the Triton attention kernel needs 80 KB of shared memory per SM, but the T4 has 64 KB. KV blocks of 16
    instead of 64 do not change this.
  - Compiled FlexAttention needs 84 KB.
  - Eager FlexAttention passes a smoke test (16 prompts in 30-39 s), but fails during the full run.
  - All Gemma and MamayLM generation therefore ran on `transformers` in float32 across both GPUs. This was much slower and
    limited SC5 to the validation set.
- **First transformers run.** `device_map="auto"` put almost all weights on GPU 0, and the SC5 job ran out of memory after
  2.4 h. Fixed by balancing memory over the two GPUs and shrinking the batch when sampling.
- **Tool use without examples** (Section 2.1).

### 2.4 Conclusions

Executing model-written code removes the arithmetic errors that limit both Gemma models, but only once the models see
examples of the format. MamayLM gains more from this than Gemma (93.8 vs 89.2 %). The largest gain comes from data:
distilling verified Qwen3-4B solutions on our own synthetic problems lifts MamayLM to 98.7 % greedy on validation and
0.994 on the public leaderboard, above the organisers' Qwen3-4B reference (97.5 %).

## 3 Final model and run instructions

### 3.1 Final model

Selected submissions:
- `eval submit - Version 1` (`submission.csv`) : fine-tuned MamayLM, tool use, greedy; validation 98.7 %, public 0.99438.
- `prompting - Version 5` (`submission_base.csv`) : MamayLM, tool use + 4 examples, no fine-tuning; validation 91.2 %, public 0.90074.

1. **Data:** 1,205 train and 2,851 synthetic problems with Qwen3-4B tool-use solutions verified by execution.
2. **Model:** MamayLM-Gemma-3-4B-IT + LoRA (r = 16), merged to 16-bit and published on Hugging Face with a model card.
3. **Inference:** tool prompt without examples, greedy, 512 new tokens; the code is executed with a 6 s timeout.
4. **Post-processing:** canonical format (decimal or reduced fraction by the rule from 1.2); `0` if no answer.

### 3.2 Reproducing the results

- **Environment:** Kaggle, *GPU T4 x2*, Internet on, `HF_TOKEN` secret (write access for notebook 03).
- **Order:**
  1. `01_prompting` → `02_teacher_data` (inputs: data, 01).
  2. `03_finetune_lora` (one T4; input 02; pushes the model to Hugging Face).
  3. `04_eval_submit` (inputs: data, 01).
  - Finished generations are cached in `gen/` and reused when a previous output is attached.
- **Settings:** shared code in `code/src` (`hw4common.py`, `worker.py`, `synth.py`); `python code/build.py` rebuilds the
  notebooks. `SEED = 42`, up to GPU non-determinism.
- **Time on 2×T4:** 01 ≈ 7.1 h (Gemma and MamayLM on `transformers`), 02 ≈ 1.0 h, 03 ≈ 1.1 h (61 min of training),
  04 ≈ 2.1 h; ≈ 11.3 h in total for the final versions. Notebook 01 also reused five Gemma runs
  cached from an earlier version (≈ 2.4 h).

## References

Gemma 3 (Gemma Team, 2025); MamayLM (INSAIT, 2025); Qwen3 (Qwen Team, 2025); LoRA (Hu et al., 2021); QLoRA (Dettmers et al.,
2023); Chain-of-Thought (Wei et al., 2022); Self-Consistency (Wang et al., 2023); PAL / Program-of-Thought (Gao et al., 2023;
Chen et al., 2023); Unsloth; vLLM (Kwon et al., 2023); TRL.

**Use of AI tools:** AI assistants (Claude) were used to draft and debug parts of the code in `code/src` and the notebooks. All experiments were run, checked and interpreted by the author, and every reported number comes from the notebooks in this repository.
