"""Shared code for all HW4 notebooks: data, validation split, prompts, generation, code execution, evaluation.

Model prompts are intentionally kept in Ukrainian (the problems are Ukrainian); everything else is English.
"""
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, getcontext
from fractions import Fraction

import pandas as pd

SEED = 42
GEMMA = "google/gemma-3-4b-it"
MAMAY = "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"
QWEN = "Qwen/Qwen3-4B"
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.environ.get("HW4_BACKEND", "auto")      # auto (vLLM, then transformers) | vllm | hf
# On 2x T4, vLLM cannot run Gemma 3 in float32 (see worker.py), so Gemma/MamayLM usually end up on the
# transformers backend; the Qwen3 teacher runs on vLLM in float16.
LAST_BACKEND = None                                    # backend that produced the last generations
FORCE = os.environ.get("HW4_FORCE", "0") == "1"      # 1 = ignore cached generations


# ============================================================ environment
def setup_hf():
    """Read HF_TOKEN from Kaggle Secrets (Add-ons -> Secrets). Needed for gated Gemma and for pushing to HF."""
    if not os.environ.get("HF_TOKEN"):
        try:
            from kaggle_secrets import UserSecretsClient
            os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception as e:  # noqa: BLE001
            print("HF_TOKEN not found in Kaggle Secrets:", type(e).__name__)
    return os.environ.get("HF_TOKEN")


def find_file(name, required=True):
    for root in [WORK, "/kaggle/input", "."]:
        hits = sorted(glob.glob(f"{root}/**/{name}", recursive=True))
        if hits:
            return hits[0]
    if required:
        raise FileNotFoundError(f"{name} not found. Attach the dataset / notebook output that contains it via Add Input.")
    return None


# ============================================================ data and split
def load_data():
    """Return (tr, val, test, sample). Fixed validation split: 20% of train, stratified by skill, seed 42."""
    train = pd.read_csv(find_file("train.csv"), dtype=str, keep_default_na=False)
    test = pd.read_csv(find_file("test.csv"), dtype=str, keep_default_na=False)
    sample = pd.read_csv(find_file("sample_submission.csv"), dtype=str, keep_default_na=False)
    vp = find_file("val_ids.json", required=False)
    if vp:
        val_ids = set(json.load(open(vp)))
    else:
        from sklearn.model_selection import train_test_split
        _, v = train_test_split(train, test_size=0.2, stratify=train["skill"], random_state=SEED)
        val_ids = set(v["id"])
    json.dump(sorted(val_ids), open(f"{WORK}/val_ids.json", "w"))
    val = train[train["id"].isin(val_ids)].reset_index(drop=True)
    tr = train[~train["id"].isin(val_ids)].reset_index(drop=True)
    print(f"train part: {len(tr)}, val: {len(val)}, test: {len(test)}")
    return tr, val, test, sample


# ============================================================ canonical answer format
# Rule verified on all 1526 train rows: if the statement contains a decimal number ("8,586"),
# a non-integer answer is written as a decimal; otherwise as a reduced fraction a/b.
# These functions only FORMAT the number produced by the model; they never compute the answer.
DEC_IN_STATEMENT = re.compile(r"\d,\d")


def parse_number(s):
    if s is None:
        return None
    if isinstance(s, Fraction):
        return s
    if isinstance(s, bool):
        return None
    if isinstance(s, (int, float)):
        s = repr(s)
    s = str(s).strip().strip("*$`'\" ").replace("\u00a0", " ").replace("\u202f", " ").replace("−", "-")
    s = re.sub(r"\\frac\{(-?\d+)\}\{(\d+)\}", r"\1/\2", s)
    s = re.sub(r"(?<=\d) (?=\d{3}\b)", "", s)            # 1 220 -> 1220
    s = s.replace(",", ".").rstrip(".")
    m = re.fullmatch(r"(-?\d+)\s+(\d+)/(\d+)", s)         # mixed number "2 1/2"
    if m:
        w, a, b = map(int, m.groups())
        return Fraction(w) + (Fraction(a, b) if w >= 0 else -Fraction(a, b)) if b else None
    try:
        x = Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None
    if re.search(r"\.\d{9,}", s):                         # float artefacts: 0.30000000000000004
        x = x.limit_denominator(10**7)
    return x


def format_fraction(x, statement):
    if x.denominator == 1:
        return str(x.numerator)
    if DEC_IN_STATEMENT.search(statement):
        d = x.denominator
        for p in (2, 5):
            while d % p == 0:
                d //= p
        if d == 1:                                        # terminating decimal: exact
            getcontext().prec = 50
            s = format(Decimal(x.numerator) / Decimal(x.denominator), "f")
        else:
            s = f"{float(x):.6f}"
        return s.rstrip("0").rstrip(".") if "." in s else s
    return f"{x.numerator}/{x.denominator}"


def to_canonical(value, statement):
    x = parse_number(value)
    return "0" if x is None else format_fraction(x, statement)


CANON_RE = re.compile(r"-?\d+|-?\d+\.\d*[1-9]|-?\d+/\d+")


# ============================================================ prompts (in Ukrainian on purpose)
SYS = "Ти вчитель математики 5 класу. Розв'язуй задачі українською мовою, уважно й точно."


def p_zero_shot(statement):
    return f"{SYS}\n\nЗадача: {statement}\n\nНапиши тільки відповідь числом у форматі:\nВідповідь: <число>"


def p_cot(statement):
    return (f"{SYS}\n\nЗадача: {statement}\n\n"
            "Розв'яжи задачу крок за кроком, кожну дію запиши окремим рядком. "
            "Багатоцифрові числа додавай і віднімай стовпчиком, перевір кожну дію. "
            "Дроби записуй у вигляді a/b, десяткові числа з комою.\n"
            "В останньому рядку напиши: Відповідь: <число>")


def make_few_shot(pool, k=3):
    """Few-shot CoT: k examples of the same skill taken from the TRAIN part only (never from val)."""
    ex = {s: g.sample(min(k, len(g)), random_state=SEED) for s, g in pool.groupby("skill")}

    def p(statement, skill):
        demos = "\n\n".join(f"Задача: {e.statement}\nВідповідь: {e.answer.replace('.', ',')}"
                            for e in ex[skill].itertuples())
        return f"Приклади задач цього типу з правильними відповідями:\n\n{demos}\n\n---\n\n{p_cot(statement)}"
    return p


TOOL_INSTR = ("Спочатку коротко (1-3 речення) опиши план розв'язання. Потім напиши програму на Python, "
              "яка обчислює відповідь. Записуй десяткові числа через Fraction('2.5'), звичайні дроби через "
              "Fraction(3, 4); можна використовувати math.gcd і math.lcm. Не використовуй round(): для "
              "округлення до сотень пиши (n + 50) // 100 * 100. Результат збережи у змінну answer. "
              "Код запиши в одному блоці ```python ... ```.")


def p_tool(statement):
    return f"{SYS}\n\nЗадача: {statement}\n\n{TOOL_INSTR}"


TOOL_DEMOS = [
    ("Обчисли: 4,07 + 12,8",
     "План: додаємо два десяткові дроби точно, через Fraction.\n"
     "```python\nanswer = Fraction('4.07') + Fraction('12.8')\n```"),
    ("У коробці було 356 олівців. Спочатку взяли 128 олівців, а потім ще 75 олівців. Скільки олівців залишилося?",
     "План: від початкової кількості віднімаємо обидві взяті кількості.\n"
     "```python\nbulo = 356\nanswer = bulo - 128 - 75\n```"),
    ("Округли число 73649 до тисяч.",
     "План: округлення до тисяч: додаємо половину розряду (500) і відкидаємо останні три цифри.\n"
     "```python\nn = 73649\nanswer = (n + 500) // 1000 * 1000\n```"),
    ("Скороти дріб 36/48 повністю. Який знаменник має скорочений дріб?",
     "План: Fraction автоматично скорочує дріб, беремо його знаменник.\n"
     "```python\nf = Fraction(36, 48)\nanswer = f.denominator\n```"),
]


def p_tool_fewshot(statement):
    demos = "\n\n".join(f"Задача: {q}\n\nРозв'язання:\n{a}" for q, a in TOOL_DEMOS)
    return f"{SYS}\n\n{TOOL_INSTR}\n\nПриклади:\n\n{demos}\n\n---\n\nЗадача: {statement}\n\nРозв'язання:"


# ============================================================ generation (separate process, so the GPU is always released)
VLLM_ATTEMPTS = 4   # number of vLLM configurations tried by worker.py (see VLLM_CONFIGS there)


def _cached(tag, n_prompts):
    """Look for finished generations in WORK/gen, then in attached inputs (e.g. the output of an earlier run)."""
    out = f"{WORK}/gen/{tag}.jsonl"
    cands = [out] + sorted(glob.glob(f"/kaggle/input/**/gen/{tag}.jsonl", recursive=True))
    for c in cands:
        if os.path.exists(c):
            rows = [json.loads(line) for line in open(c)]
            if len(rows) == n_prompts:
                if c != out:
                    with open(out, "w") as f:
                        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
                return rows
    return None


def run_jobs(model, jobs, max_model_len=2048, thinking=False, n_gpus=None):
    """jobs: [{"tag", "prompts", "n", "temperature", "max_tokens"}] -> {tag: [[text, ...], ...]}.
    The model is loaded once for all jobs. Results are cached in WORK/gen/<tag>.jsonl; finished jobs are
    also picked up from attached inputs. If vLLM fails to start, several safer configurations are tried."""
    global LAST_BACKEND
    os.makedirs(f"{WORK}/gen", exist_ok=True)
    res, todo = {}, []
    for j in jobs:
        rows = None if FORCE else _cached(j["tag"], len(j["prompts"]))
        if rows is not None:
            LAST_BACKEND = LAST_BACKEND or "cache"
            res[j["tag"]] = rows
            print(f"[{j['tag']}] loaded from cache")
            continue
        inp = f"{WORK}/gen/{j['tag']}.in.jsonl"
        with open(inp, "w") as f:
            for p in j["prompts"]:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        todo.append({"inp": inp, "out": f"{WORK}/gen/{j['tag']}.jsonl", "n": j.get("n", 1),
                     "temperature": j.get("temperature", 0.0), "max_tokens": j.get("max_tokens", 768),
                     "tag": j["tag"], "n_prompts": len(j["prompts"])})
    if not todo:
        return res

    # remember which vLLM configuration worked, so later calls start from it
    ok_path = f"{WORK}/gen/vllm_ok_attempt.txt"
    start = int(open(ok_path).read()) if os.path.exists(ok_path) else 0
    family = "gemma" if re.search("gemma|mamay", model.lower()) else "other"
    failed_marker = f"{WORK}/gen/vllm_failed_{family}"
    use_vllm = BACKEND == "vllm" or (BACKEND == "auto" and not os.path.exists(failed_marker))
    attempts = [f"vllm:{k}" for k in range(start, VLLM_ATTEMPTS)] if use_vllm else []
    if BACKEND == "auto" and not use_vllm:
        print(f"vLLM already failed for {family} models in this session -> using transformers")
    if BACKEND in ("auto", "hf"):
        attempts.append("hf")

    def done(j):
        return os.path.exists(j["out"]) and sum(1 for _ in open(j["out"])) == j["n_prompts"]

    for b in attempts:
        pending = [j for j in todo if not done(j)]
        if not pending:
            break
        spec = f"{WORK}/gen/spec_{int(time.time())}.json"
        json.dump({"model": model, "jobs": pending, "max_model_len": max_model_len, "thinking": thinking,
                   "n_gpus": n_gpus}, open(spec, "w"))
        t0 = time.time()
        p = subprocess.run([sys.executable, os.path.join(HERE, "worker.py"), spec, b],
                           capture_output=True, text=True, env=os.environ.copy())
        log = (p.stdout + "\n" + p.stderr).splitlines()
        log_path = f"{WORK}/gen/worker_{b.replace(':', '_')}.log"
        open(log_path, "w").write("\n".join(log))
        for line in log:
            if line.startswith("[worker]"):
                print(line)
        if p.returncode == 3:                 # no such vLLM config for this model family
            if b == f"vllm:{VLLM_ATTEMPTS - 1}":
                open(failed_marker, "w").write("all vLLM configs failed")
            continue
        if p.returncode == 0:
            LAST_BACKEND = b
            print(f"{model.split('/')[-1]}: {len(pending)} job(s) in {time.time() - t0:.0f} s, backend={b}")
            if b.startswith("vllm:"):
                open(ok_path, "w").write(b.split(":")[1])
            continue
        errs = [ln for ln in log if re.search(r"Error|error:|Exception|not supported|nsupported|capability|slow", ln)
                and "Traceback" not in ln and "expandable_segments" not in ln and "FA version" not in ln][-8:]
        if b == f"vllm:{VLLM_ATTEMPTS - 1}":
            open(failed_marker, "w").write("all vLLM configs failed")
        print(f"backend={b} failed after {time.time() - t0:.0f} s (full log: {log_path}). Key lines:\n  "
              + "\n  ".join(errs or log[-20:]))
    missing = [j["tag"] for j in todo if not done(j)]
    if missing:
        raise RuntimeError(f"Generation failed for {missing}. Send the 'Key lines' above (or the worker logs).")
    for j in todo:
        res[j["tag"]] = [json.loads(line) for line in open(j["out"])]
    return res


# ============================================================ answer extraction
ANS_RE = re.compile(r"Відповідь\s*[:：]?\s*[*$\\(\s]*(?:\\boxed\{)?\s*(-?\d[\d \u00a0.,/]*)")
NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?(?:/\d+)?")


def extract_text_answer(text):
    m = ANS_RE.findall(text or "")
    if m:
        return m[-1].strip().rstrip(".,")
    m = re.findall(r"\\boxed\{([^}]*)\}", text or "")
    if m:
        return m[-1]
    nums = NUM_RE.findall(text or "")
    return nums[-1] if nums else None


CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def extract_code(text):
    m = CODE_RE.findall(text or "")
    return m[-1] if m else None


RUNNER = """
import math, sys
from fractions import Fraction
from decimal import Decimal
answer = None
exec(compile(open(sys.argv[1], encoding='utf-8').read(), 'model_code', 'exec'))
a = answer
if isinstance(a, Decimal): a = Fraction(a)
if isinstance(a, Fraction): print('FRAC', a.numerator, a.denominator)
elif isinstance(a, float): print('VAL', repr(a))
else: print('VAL', a)
"""


def run_code(code, timeout=6):
    """Run model-written code in a separate process with a timeout. Returns a Fraction / string, or None."""
    if not code:
        return None
    d = tempfile.mkdtemp()
    cp, rp = os.path.join(d, "c.py"), os.path.join(d, "r.py")
    open(cp, "w", encoding="utf-8").write(code)
    open(rp, "w", encoding="utf-8").write(RUNNER)
    try:
        out = subprocess.run([sys.executable, rp, cp], capture_output=True, text=True, timeout=timeout, cwd=d)
        lines = [ln for ln in out.stdout.splitlines() if ln.startswith(("FRAC ", "VAL "))]
        if out.returncode != 0 or not lines:
            return None
        last = lines[-1].split(" ", 1)
        if last[0] == "FRAC":
            a, b = last[1].split()
            return Fraction(int(a), int(b))
        return None if last[1].strip() in ("None", "") else last[1].strip()
    except subprocess.TimeoutExpired:
        return None
    finally:
        for f in (cp, rp):
            if os.path.exists(f):
                os.remove(f)
        os.rmdir(d)


def answers_from_texts(texts, statements, mode, workers=8):
    """texts: [[t1..tn] per problem] -> [[canonical answer or None, ...]]."""
    flat = [(i, t) for i, ts in enumerate(texts) for t in ts]
    results = {}
    if mode == "tool":                      # identical code is executed only once
        codes = sorted({c for _, t in flat if (c := extract_code(t))})
        with ThreadPoolExecutor(workers) as ex:
            results = dict(zip(codes, ex.map(run_code, codes)))

    def one(it):
        i, t = it
        v = results.get(extract_code(t)) if mode == "tool" else None
        if v is None:                       # tool: fall back to a textual answer; text: plain extraction
            v = extract_text_answer(t) if mode == "text" or "Відповідь" in (t or "") else None
        x = parse_number(v)
        return i, (None if x is None else format_fraction(x, statements[i]))

    out = [[] for _ in texts]
    with ThreadPoolExecutor(workers) as ex:
        for i, a in ex.map(one, flat):
            out[i].append(a)
    return out


def majority(votes):
    """Self-consistency: the most frequent answer; ties go to the answer that appeared first."""
    v = [a for a in votes if a is not None]
    if not v:
        return "0"
    c = Counter(v)
    best = max(c.values())
    return next(a for a in v if c[a] == best)


# ============================================================ evaluation and error analysis
def evaluate(df, preds, name, votes=None):
    d = df[["id", "skill", "statement", "answer", "typical_errors"]].copy()
    d["pred"] = preds
    d["ok"] = d["pred"] == d["answer"]
    if votes is not None:
        d["votes"] = [json.dumps(v, ensure_ascii=False) for v in votes]
    os.makedirs(f"{WORK}/results", exist_ok=True)
    d.to_csv(f"{WORK}/results/val_{name}.csv", index=False)
    return d


def typical_error_label(row):
    if row["ok"]:
        return None
    if row["pred"] == "0":
        return "no_answer"
    try:
        for e in json.loads(row["typical_errors"]):
            if str(e.get("value")) == row["pred"]:
                return e.get("id")
    except Exception:  # noqa: BLE001
        pass
    return "other"


def error_summary(d, top=12):
    lab = d.apply(typical_error_label, axis=1).dropna()
    return lab.value_counts().head(top)


def check_submission(sub, sample):
    assert list(sub.columns) == ["id", "answer"], sub.columns
    assert len(sub) == len(sample) and (sub["id"].values == sample["id"].values).all(), "id order / count mismatch"
    bad = ~sub["answer"].astype(str).str.fullmatch(CANON_RE.pattern)
    print(f"submission OK: {len(sub)} rows, non-canonical answers: {int(bad.sum())}")
