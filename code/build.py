"""Builds 4 self-contained Kaggle notebooks from src/*.py and the cells below."""
import json
import os

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
OUT = os.path.dirname(os.path.abspath(__file__))   # notebooks are written to ./notebooks


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}


def writefile(name):
    return code(f"%%writefile {name}\n" + open(os.path.join(SRC, name), encoding="utf-8").read())


def save(fname, cells):
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i:02d}"
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    os.makedirs(os.path.join(OUT, "notebooks"), exist_ok=True)
    with open(os.path.join(OUT, "notebooks", fname), "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)


COMMON = [writefile("hw4common.py"), writefile("worker.py")]
PIP_VLLM = code("""
# vLLM for fast generation. If the default configuration fails, hw4common tries safer vLLM configurations
# (see VLLM_CONFIGS in worker.py). Set HW4_BACKEND=auto to also allow the slow transformers fallback.
!pip install -q -U vllm 2>&1 | tail -n 3
!nvidia-smi --query-gpu=index,name,memory.total --format=csv
!python -c "import sys, torch, vllm; print('python', sys.version.split()[0], '| torch', torch.__version__, '| vllm', vllm.__version__, '| GPUs', torch.cuda.device_count())"
""")

# =====================================================================================  01
nb1 = [md("""
# 01. Prompting: Gemma-3-4B vs MamayLM-4B on the validation split

**Kaggle settings:** Accelerator **GPU T4 x2**, Internet **On**, secret `HF_TOKEN` (Add-ons → Secrets),
Input: the competition data. Run with *Save Version → Save & Run All*.

What this notebook does:
1. fixes the validation split (20% of train, stratified by `skill`, saved to `val_ids.json`);
2. compares 6 strategies on both models: zero-shot, CoT, few-shot CoT, tool use (the model writes Python,
   we execute it), tool use with examples, tool use + self-consistency (5 samples, majority vote);
3. reports accuracy per skill and analyses typical errors (matches with `typical_errors`);
4. makes a baseline submission with the best strategy.
"""), PIP_VLLM, *COMMON, code("""
import json, os
import pandas as pd
import hw4common as H

H.setup_hf()
tr, val, test, sample = H.load_data()
few = H.make_few_shot(tr, k=3)

# name: (prompt builder, extraction mode, n samples, temperature, max_tokens)
STRATEGIES = {
    "zero_shot":         (lambda r: H.p_zero_shot(r.statement),       "text", 1, 0.0, 64),
    "cot":               (lambda r: H.p_cot(r.statement),             "text", 1, 0.0, 768),
    "few_shot_cot":      (lambda r: few(r.statement, r.skill),        "text", 1, 0.0, 768),
    "tool":              (lambda r: H.p_tool(r.statement),            "tool", 1, 0.0, 512),
    "tool_few_shot":     (lambda r: H.p_tool_fewshot(r.statement),    "tool", 1, 0.0, 512),
    "tool_few_shot_sc5": (lambda r: H.p_tool_fewshot(r.statement),    "tool", 5, 0.7, 512),
}
MODELS = {"gemma": H.GEMMA, "mamay": H.MAMAY}
"""), code("""
rows, per_skill, details = [], {}, {}
S = val["statement"].tolist()
for mk, model in MODELS.items():
    jobs = [dict(tag=f"val_{mk}_{s}", prompts=[pf(r) for r in val.itertuples()], n=n, temperature=t, max_tokens=mt)
            for s, (pf, mode, n, t, mt) in STRATEGIES.items()]
    gens = H.run_jobs(model, jobs)
    for s, (pf, mode, n, t, mt) in STRATEGIES.items():
        texts = gens[f"val_{mk}_{s}"]
        votes = H.answers_from_texts(texts, S, mode)
        name = f"{mk}_{s}"
        d = H.evaluate(val, [H.majority(v) for v in votes], name, votes)
        d["raw"] = [ts[0][:600] for ts in texts]
        details[name] = d
        rows.append({"model": mk, "strategy": s, "accuracy": d["ok"].mean(),
                     "no_answer_share": sum(all(a is None for a in v) for v in votes) / len(votes)})
        per_skill[name] = d.groupby("skill")["ok"].mean()

res = pd.DataFrame(rows)
res.to_csv(f"{H.WORK}/results/prompting_results.csv", index=False)
res.pivot(index="strategy", columns="model", values="accuracy").loc[list(STRATEGIES)].round(3)
"""), md("### Accuracy per skill (all strategies)"), code("""
ps = pd.DataFrame(per_skill).round(2)
ps.to_csv(f"{H.WORK}/results/per_skill_prompting.csv")
ps.style.background_gradient(cmap="RdYlGn", vmin=0.5, vmax=1.0).format("{:.2f}")
"""), md("""
### Error analysis
For every wrong answer we check whether the prediction equals one of the `typical_errors` values
(i.e. the model made a "classic" student mistake), whether there is no answer at all, or whether it is another error.
"""), code("""
best = {mk: res[res.model == mk].sort_values("accuracy").iloc[-1].strategy for mk in MODELS}
best_cot = {mk: details[f"{mk}_cot"] for mk in MODELS}
summary = {}
for mk in MODELS:
    summary[f"{mk}: cot"] = H.error_summary(best_cot[mk])
    summary[f"{mk}: {best[mk]}"] = H.error_summary(details[f"{mk}_{best[mk]}"])
err = pd.DataFrame(summary).fillna(0).astype(int)
err.to_csv(f"{H.WORK}/results/error_types.csv")
err
"""), code("""
# A few errors of the best strategy (truncated to 300 characters)
mk = res.sort_values("accuracy").iloc[-1].model
d = details[f"{mk}_{best[mk]}"]
wrong = d[~d["ok"]].sample(min(6, (~d["ok"]).sum()), random_state=0)
for r in wrong.itertuples():
    print(f"[{r.skill}] {r.statement}\\n  gold: {r.answer} | model: {r.pred}\\n  output: {r.raw[:300]!r}\\n")
"""), md("""
### Baseline submission
The best single-sample strategy (by val accuracy) applied to the test set: a valid submission before any
fine-tuning. Self-consistency is skipped here because on the transformers backend 5 samples × 3561 problems
would take many GPU hours.
"""), code("""
single = [s for s, v in STRATEGIES.items() if v[2] == 1]
top = res[res.strategy.isin(single)].sort_values("accuracy").iloc[-1]
pf, mode, n, t, mt = STRATEGIES[top.strategy]
tag = f"test_{top.model}_{top.strategy}"
texts = H.run_jobs(MODELS[top.model], [dict(tag=tag, prompts=[pf(r) for r in test.itertuples()],
                                            n=n, temperature=t, max_tokens=mt)])[tag]
votes = H.answers_from_texts(texts, test["statement"].tolist(), mode)
pred = pd.DataFrame({"id": test["id"], "answer": [H.majority(v) for v in votes]})
sub = sample[["id"]].merge(pred, on="id", how="left").fillna({"answer": "0"})
H.check_submission(sub, sample)
sub.to_csv(f"{H.WORK}/submission_base.csv", index=False)
print("Saved submission_base.csv:", top.model, top.strategy, f"(val acc {top.accuracy:.3f})")
""")]
save("01_prompting.ipynb", nb1)

# =====================================================================================  02
nb2 = [md("""
# 02. Fine-tuning data: synthetic problems + distillation from Qwen3-4B

**Kaggle settings:** GPU **T4 x2**, Internet **On**, secret `HF_TOKEN`.
Input: the competition data (+ preferably the output of notebook 01, to reuse the same `val_ids.json`).

1. Generate synthetic problems for all 29 skills with our own code (the generator computes the answer).
   Problems whose statement coincides with a test or val statement are dropped.
2. The teacher **Qwen3-4B** (no thinking) writes "plan + Python code" solutions for the train part
   (without val) and the synthetic problems, 4 samples per problem.
3. Execute the code and **keep only solutions with the correct answer** and a Ukrainian plan (rejection sampling).
4. Save `sft_data.jsonl` in chat format; the user prompt is the same `p_tool` that is used at inference.

Qwen3 is used only as a teacher for training data; it never sees or answers the test set.
"""), PIP_VLLM, *COMMON, writefile("synth.py"), code("""
import json, re
import pandas as pd
import hw4common as H
import synth

H.setup_hf()
tr, val, test, sample = H.load_data()

SYN_PER_SKILL = 100      # 29 skills x 100 = 2900 synthetic problems
N_SAMPLES = 4            # teacher samples per problem

exclude = set(test["statement"]) | set(val["statement"])
syn = pd.DataFrame(synth.make_synthetic(SYN_PER_SKILL, exclude))
pool = pd.concat([tr.assign(source="train")[["id", "skill", "statement", "answer", "source"]],
                  syn.assign(source="synthetic")], ignore_index=True)
pool.to_csv(f"{H.WORK}/sft_pool.csv", index=False)
pool["source"].value_counts()
"""), code("""
jobs = [dict(tag="teacher_pool", prompts=[H.p_tool_fewshot(s) for s in pool["statement"]],
             n=N_SAMPLES, temperature=0.7, max_tokens=512),
        # reference only: teacher accuracy on val (Qwen is NOT used to answer the test set)
        dict(tag="teacher_val", prompts=[H.p_tool_fewshot(s) for s in val["statement"]],
             n=1, temperature=0.0, max_tokens=512)]
gens = H.run_jobs(H.QWEN, jobs, thinking=False)

tv = H.answers_from_texts(gens["teacher_val"], val["statement"].tolist(), "tool")
tval = H.evaluate(val, [H.majority(v) for v in tv], "teacher_qwen3_tool_few_shot", tv)
print(f"Qwen3-4B (teacher) on val: {tval['ok'].mean():.3f}")
"""), code("""
votes = H.answers_from_texts(gens["teacher_pool"], pool["statement"].tolist(), "tool")
RU = re.compile("[ыэъёЫЭЪЁ]")   # letters that exist in Russian but not in Ukrainian

def clean(t):
    t = t.strip()
    end = t.rfind("```")
    return t[:end + 3].strip() if end > 0 else t

def good(t):
    c = H.extract_code(t)
    plan = t.split("```")[0]
    return (c is not None and "answer" in c and len(t) < 1500
            and re.search("[а-яіїєґ]", plan, re.I) is not None and not RU.search(plan))

recs, stat = [], []
for i, r in enumerate(pool.itertuples()):
    cands = [clean(t) for t, a in zip(gens["teacher_pool"][i], votes[i]) if a == r.answer and good(t)]
    stat.append({"skill": r.skill, "source": r.source,
                 "any_correct": any(a == r.answer for a in votes[i]), "kept": bool(cands)})
    if cands:
        recs.append({"id": r.id, "skill": r.skill, "source": r.source,
                     "messages": [{"role": "user", "content": H.p_tool(r.statement)},
                                  {"role": "assistant", "content": cands[0]}]})

with open(f"{H.WORK}/sft_data.jsonl", "w") as f:
    for x in recs:
        f.write(json.dumps(x, ensure_ascii=False) + "\\n")
st = pd.DataFrame(stat)
info = {"pool": len(pool), "kept": len(recs), "by_source": st.groupby("source")["kept"].sum().to_dict(),
        "teacher_val_acc": round(float(tval["ok"].mean()), 4), "teacher": H.QWEN,
        "samples_per_problem": N_SAMPLES, "synthetic_per_skill": SYN_PER_SKILL}
json.dump(info, open(f"{H.WORK}/sft_stats.json", "w"), indent=1)
print(json.dumps(info, ensure_ascii=False))
st.groupby("skill")[["any_correct", "kept"]].mean().round(2).sort_values("kept").head(10)
"""), code("""
# One training example
print(recs[0]["messages"][1]["content"])
""")]
save("02_teacher_data.ipynb", nb2)

# =====================================================================================  03
nb3 = [md("""
# 03. LoRA SFT of MamayLM-4B (Unsloth, 4-bit) + publishing on Hugging Face

**Kaggle settings:** GPU **T4** (one is enough), Internet **On**, secret `HF_TOKEN` with **write** access.
Input: the output of notebook 02 (`sft_data.jsonl`, `sft_stats.json`).

Unsloth handles the Gemma 3 float16 overflow issue on T4.
Result: a LoRA adapter and merged 16-bit weights on HF, both with a model card.
"""), code("""
!pip install -q unsloth 2>&1 | tail -n 3
"""), writefile("hw4common.py"), code("""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from unsloth import FastModel
from unsloth.chat_templates import get_chat_template, train_on_responses_only
import json, random
import pandas as pd
from datasets import Dataset
from trl import SFTTrainer, SFTConfig
from huggingface_hub import HfApi
import hw4common as H

TOKEN = H.setup_hf()
USER = HfApi().whoami(token=TOKEN)["name"]
BASE = H.MAMAY
REPO_LORA = f"{USER}/MamayLM-4B-ucu-math-lora"
REPO_MERGED = f"{USER}/MamayLM-4B-ucu-math"
CFG = dict(max_len=1024, r=16, alpha=16, epochs=2, lr=2e-4, batch=4, grad_accum=4, seed=H.SEED)
print(USER, CFG)
"""), code("""
model, tokenizer = FastModel.from_pretrained(BASE, max_seq_length=CFG["max_len"], load_in_4bit=True,
                                             full_finetuning=False, token=TOKEN)
model = FastModel.get_peft_model(model, finetune_vision_layers=False, finetune_language_layers=True,
                                 finetune_attention_modules=True, finetune_mlp_modules=True,
                                 r=CFG["r"], lora_alpha=CFG["alpha"], lora_dropout=0, bias="none",
                                 random_state=CFG["seed"])
tokenizer = get_chat_template(tokenizer, chat_template="gemma-3")
"""), code("""
recs = [json.loads(l) for l in open(H.find_file("sft_data.jsonl"))]
random.Random(H.SEED).shuffle(recs)
texts = [tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False).removeprefix("<bos>")
         for r in recs]
ds = Dataset.from_dict({"text": texts})
print(len(ds), "examples;", pd.Series([r["source"] for r in recs]).value_counts().to_dict())
print(texts[0][:700])
"""), code("""
args = SFTConfig(dataset_text_field="text", per_device_train_batch_size=CFG["batch"],
                 gradient_accumulation_steps=CFG["grad_accum"], warmup_steps=20, num_train_epochs=CFG["epochs"],
                 learning_rate=CFG["lr"], logging_steps=25, optim="adamw_8bit", weight_decay=0.01,
                 lr_scheduler_type="linear", seed=CFG["seed"], report_to="none", output_dir=f"{H.WORK}/ckpt",
                 save_strategy="no")
try:
    trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=ds, args=args)
except TypeError:
    trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=ds, args=args)
trainer = train_on_responses_only(trainer, instruction_part="<start_of_turn>user\\n",
                                  response_part="<start_of_turn>model\\n")
stats = trainer.train()
pd.DataFrame(trainer.state.log_history).to_csv(f"{H.WORK}/train_log.csv", index=False)
print(f"train loss {stats.training_loss:.4f}, time {stats.metrics['train_runtime'] / 60:.1f} min")
"""), md("### Sanity check: the model produces a sensible solution"), code("""
tr, val, test, sample = H.load_data()
for st in val["statement"].head(2):
    msgs = [{"role": "user", "content": [{"type": "text", "text": H.p_tool(st)}]}]
    text = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    enc = tokenizer(text=[text], return_tensors="pt").to("cuda")
    out = model.generate(**enc, max_new_tokens=300, do_sample=False)
    print(st, "\\n", tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)[0], "\\n---")
"""), md("### Publish on Hugging Face"), code("""
model.save_pretrained(f"{H.WORK}/lora")
tokenizer.save_pretrained(f"{H.WORK}/lora")
model.push_to_hub(REPO_LORA, token=TOKEN)
tokenizer.push_to_hub(REPO_LORA, token=TOKEN)
model.push_to_hub_merged(REPO_MERGED, tokenizer, save_method="merged_16bit", token=TOKEN)
"""), code('''
info = json.load(open(H.find_file("sft_stats.json")))
CARD = f"""---
base_model: {BASE}
language: [uk]
library_name: transformers
tags: [math, ukrainian, lora, unsloth, distillation, tool-use]
license: gemma
---
# MamayLM-4B for grade-5 math word problems in Ukrainian (UCU AI 2026, HW4)

LoRA SFT of [{BASE}](https://huggingface.co/{BASE}). The model solves Ukrainian word problems in the format
"short plan + Python code"; the code is executed separately and the variable `answer` is the prediction.

## Training data
- Problems: the train part of the competition `train.csv` (validation split excluded, {info['by_source'].get('train', 0)} examples)
  and our own synthetic problems generated with our code for 29 skills ({info['by_source'].get('synthetic', 0)} examples;
  answers computed by the generator; problems that coincide with test/val statements were dropped).
- Solutions: teacher `{info['teacher']}` (no thinking), {info['samples_per_problem']} samples per problem, temperature 0.7.
  Only solutions whose code returns the correct answer and whose plan is in Ukrainian were kept (rejection sampling).
- Total: {info['kept']} examples from {info['pool']} problems.

## Training setup
Unsloth, 4-bit QLoRA, r={CFG['r']}, alpha={CFG['alpha']}, lr={CFG['lr']}, epochs={CFG['epochs']},
batch {CFG['batch']}×{CFG['grad_accum']}, max_len {CFG['max_len']}, loss on responses only, 1x T4.
Merged 16-bit weights: [{REPO_MERGED}](https://huggingface.co/{REPO_MERGED}); adapter: [{REPO_LORA}](https://huggingface.co/{REPO_LORA}).

## Validation
Fixed stratified 20% split of `train.csv` (seed 42).
<!--VAL-->Results are added by notebook 04.<!--/VAL-->
"""
api = HfApi(token=TOKEN)
for repo in (REPO_LORA, REPO_MERGED):
    api.upload_file(path_or_fileobj=CARD.encode(), path_in_repo="README.md", repo_id=repo)
print("Done:", f"https://huggingface.co/{REPO_MERGED}")
''')]
save("03_finetune_lora.ipynb", nb3)

# =====================================================================================  04
nb4 = [md("""
# 04. Evaluate the fine-tuned model, compare with prompting, final submissions

**Kaggle settings:** GPU **T4 x2**, Internet **On**, secret `HF_TOKEN`.
Input: the competition data + the output of notebook 01 (for the prompting comparison and the same `val_ids.json`).
"""), PIP_VLLM, *COMMON, code("""
import json, re
import pandas as pd
from huggingface_hub import HfApi
import hw4common as H

TOKEN = H.setup_hf()
USER = HfApi().whoami(token=TOKEN)["name"]
FT_MODEL = f"{USER}/MamayLM-4B-ucu-math"
tr, val, test, sample = H.load_data()
S, T = val["statement"].tolist(), test["statement"].tolist()

CONFIGS = {"ft_tool": (1, 0.0), "ft_tool_sc5": (5, 0.7)}
jobs = [dict(tag=f"val_{k}", prompts=[H.p_tool(s) for s in S], n=n, temperature=t, max_tokens=512)
        for k, (n, t) in CONFIGS.items()]
jobs.append(dict(tag="test_ft_tool", prompts=[H.p_tool(s) for s in T], n=1, temperature=0.0, max_tokens=512))
gens = H.run_jobs(FT_MODEL, jobs)
# Self-consistency on the 3561 test problems is affordable only with vLLM (hours on transformers).
if (H.LAST_BACKEND or "").startswith("vllm"):
    gens.update(H.run_jobs(FT_MODEL, [dict(tag="test_ft_tool_sc5", prompts=[H.p_tool(s) for s in T],
                                             n=5, temperature=0.7, max_tokens=512)]))
print("backend:", H.LAST_BACKEND, "| test configs:", [k for k in CONFIGS if f"test_{k}" in gens])
"""), code("""
rows, details = [], {}
for k in CONFIGS:
    v = H.answers_from_texts(gens[f"val_{k}"], S, "tool")
    d = H.evaluate(val, [H.majority(x) for x in v], k, v)
    details[k] = d
    rows.append({"model": "mamay_ft", "strategy": k, "accuracy": d["ok"].mean()})
ft = pd.DataFrame(rows)

pp = H.find_file("prompting_results.csv", required=False)
prompting = pd.read_csv(pp) if pp else pd.DataFrame(columns=["model", "strategy", "accuracy"])
allres = pd.concat([prompting[["model", "strategy", "accuracy"]], ft], ignore_index=True).sort_values("accuracy")
allres.to_csv(f"{H.WORK}/results/all_results.csv", index=False)
try:
    open(f"{H.WORK}/results_table.md", "w").write(allres.round(3).to_markdown(index=False))
except ImportError:
    pass
allres.round(3)
"""), code("""
# Per skill: best prompting vs fine-tuned
best_ft = ft.sort_values("accuracy").iloc[-1].strategy
cmp = {f"FT {best_ft}": details[best_ft].groupby("skill")["ok"].mean()}
if len(prompting):
    bp = prompting.sort_values("accuracy").iloc[-1]
    f = H.find_file(f"val_{bp.model}_{bp.strategy}.csv", required=False)
    if f:
        cmp[f"prompt {bp.model}_{bp.strategy}"] = pd.read_csv(f, dtype=str).assign(
            ok=lambda x: x["ok"] == "True").groupby("skill")["ok"].mean()
cmp = pd.DataFrame(cmp).round(2)
cmp.to_csv(f"{H.WORK}/results/per_skill_ft_vs_prompt.csv")
display(cmp.sort_values(cmp.columns[0]).head(12))
H.error_summary(details[best_ft])
"""), md("### Submissions: best configuration by val + an alternative"), code("""
def make_sub(k):
    v = H.answers_from_texts(gens[f"test_{k}"], T, "tool")
    pred = pd.DataFrame({"id": test["id"], "answer": [H.majority(x) for x in v]})
    sub = sample[["id"]].merge(pred, on="id", how="left").fillna({"answer": "0"})
    H.check_submission(sub, sample)
    return sub

order = [k for k in ft.sort_values("accuracy", ascending=False)["strategy"] if f"test_{k}" in gens]
acc = ft.set_index("strategy").accuracy
make_sub(order[0]).to_csv(f"{H.WORK}/submission.csv", index=False)
print("submission.csv     =", order[0], f"(val {acc[order[0]]:.3f})")
if len(order) > 1:
    make_sub(order[1]).to_csv(f"{H.WORK}/submission_alt.csv", index=False)
    print("submission_alt.csv =", order[1], f"(val {acc[order[1]]:.3f})")
"""), code("""
# Update the HF model card with the validation results
from huggingface_hub import hf_hub_download
api = HfApi(token=TOKEN)
table = "\\n".join(f"| {r.strategy} | {r.accuracy:.3f} |" for r in allres.itertuples() if r.model in ("mamay", "mamay_ft"))
val_txt = f"| Configuration (MamayLM) | Val accuracy |\\n|---|---|\\n{table}\\n"
for repo in (FT_MODEL, FT_MODEL + "-lora"):
    p = hf_hub_download(repo, "README.md", token=TOKEN, force_download=True)
    card = re.sub(r"<!--VAL-->.*?<!--/VAL-->", f"<!--VAL-->\\n{val_txt}<!--/VAL-->", open(p).read(), flags=re.S)
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo)
print(val_txt)
""")]
save("04_eval_submit.ipynb", nb4)
print("notebooks written to", os.path.join(OUT, "notebooks"))
