"""Generation process: python worker.py spec.json [vllm|hf]. Launched by hw4common.run_jobs.

Gemma 3 on T4: there is no bf16, and Gemma 3 can overflow in float16. So on 2x T4 the model runs
in float32 with tensor parallel = 2 (~8.6 GB of weights per GPU); on a single T4 it runs in float16
with a check that the outputs are not empty.
"""
import json
import os
import re
import sys
import time


def log(*a):
    print("[worker]", *a, flush=True)


def load_rows(path):
    return [json.loads(line) for line in open(path)]


def write_rows(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sanity(tag, outs):
    flat = [t for ts in outs for t in ts]
    empty = sum(1 for t in flat if len(t.strip()) < 2)
    digits = sum(1 for t in flat if any(c.isdigit() for c in t))
    log(f"{tag}: {len(outs)} problems, empty outputs {empty}/{len(flat)}, outputs with digits {digits}/{len(flat)}")
    if flat and empty / len(flat) > 0.2:
        raise RuntimeError(f"{tag}: too many empty outputs - probably a float16 overflow")


# vLLM configurations tried in order by hw4common.run_jobs (one fresh process per attempt).
# Findings on Kaggle 2x T4 with vLLM 0.34 (see the report):
#  - vLLM forbids float16 for Gemma 3 and T4 has no bfloat16, so Gemma must run in float32;
#  - in float32 the TRITON_ATTN kernel needs 80 KB of shared memory per SM (T4 has 64 KB), even with block_size 16;
#  - compiled FlexAttention needs 84 KB; eager FlexAttention starts, but hits torch.dynamo's recompile limit.
# So for Gemma we only try eager FlexAttention with a much higher recompile limit; everything else
# (e.g. the Qwen3 teacher in float16) uses the default configuration.
GEMMA_CONFIGS = [
    dict(name="float32 TP2, eager FlexAttention, block_size 16, high recompile limit", dtype="plan", tp=2,
         eager=True, block_size=16, backend="FLEX_ATTENTION", dynamo_limit=True),
]
DEFAULT_CONFIGS = [
    dict(name="default", dtype="plan", tp=2, eager=False, block_size=None, backend=None, dynamo_limit=False),
    dict(name="eager", dtype="plan", tp=2, eager=True, block_size=None, backend=None, dynamo_limit=False),
]
SITECUSTOMIZE = """
try:
    import torch._dynamo
    c = torch._dynamo.config
    for name in ("recompile_limit", "cache_size_limit"):
        if hasattr(c, name):
            setattr(c, name, 4096)
    for name in ("accumulated_recompile_limit", "accumulated_cache_size_limit"):
        if hasattr(c, name):
            setattr(c, name, 65536)
except Exception:
    pass
"""


def raise_dynamo_limits():
    """Raise torch.dynamo recompile limits in this process and in every process vLLM spawns
    (via a sitecustomize.py on PYTHONPATH, which Python imports at start-up)."""
    d = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "sitecustom")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "sitecustomize.py"), "w") as f:
        f.write(SITECUSTOMIZE)
    os.environ["PYTHONPATH"] = d + os.pathsep + os.environ.get("PYTHONPATH", "")
    exec(SITECUSTOMIZE)


def engine_kwargs(cfg):
    """Translate a config into LLM(...) kwargs that this vLLM version actually accepts."""
    import dataclasses
    from vllm.engine.arg_utils import EngineArgs
    fields = {f.name for f in dataclasses.fields(EngineArgs)}
    kw = {}
    if cfg["block_size"] and "block_size" in fields:
        kw["block_size"] = cfg["block_size"]
    if cfg["backend"]:
        os.environ["VLLM_ATTENTION_BACKEND"] = cfg["backend"]          # older vLLM versions
        if "attention_backend" in fields:                             # newer versions
            kw["attention_backend"] = cfg["backend"]
        elif "attention_config" in fields:
            kw["attention_config"] = {"backend": cfg["backend"]}
    return kw


def check_language(tag, outs, is_gemma):
    """float16 overflow in Gemma 3 can produce non-empty garbage; Ukrainian prompts should give Cyrillic answers."""
    if not is_gemma:
        return
    flat = [t for ts in outs for t in ts][:200]
    cyr = sum(1 for t in flat if re.search("[а-яіїєґ]", t, re.I))
    if flat and cyr / len(flat) < 0.3 and "zero_shot" not in tag:
        raise RuntimeError(f"{tag}: only {cyr}/{len(flat)} outputs contain Cyrillic text - output looks garbled")


def main():
    spec = json.load(open(sys.argv[1]))
    backend = sys.argv[2] if len(sys.argv) > 2 else "vllm:0"
    import torch
    ngpu = spec.get("n_gpus") or torch.cuda.device_count()
    model = spec["model"]
    low = model.lower()
    is_gemma = "gemma" in low or "mamay" in low
    is_qwen3 = "qwen3" in low
    plan_dtype = "float32" if (is_gemma and ngpu >= 2) else "float16"
    t0 = time.time()

    if backend.startswith("vllm"):
        configs = GEMMA_CONFIGS if is_gemma else DEFAULT_CONFIGS
        k = int(backend.split(":")[1]) if ":" in backend else 0
        if k >= len(configs):
            log(f"no vLLM config #{k} for this model - skipping")
            sys.exit(3)
        cfg = configs[k]
        if cfg["dynamo_limit"]:
            raise_dynamo_limits()
        dtype = plan_dtype if cfg["dtype"] == "plan" else cfg["dtype"]
        tp = max(1, min(ngpu, cfg["tp"]))
        log(f"model={model} backend=vllm config='{cfg['name']}' gpus={ngpu} dtype={dtype} tp={tp}")
        from vllm import LLM, SamplingParams
        kw = dict(model=model, dtype=dtype, tensor_parallel_size=tp, enforce_eager=cfg["eager"],
                  max_model_len=spec.get("max_model_len", 2048), gpu_memory_utilization=0.90, seed=42)
        if is_gemma:
            kw["limit_mm_per_prompt"] = {"image": 0}
        kw.update(engine_kwargs(cfg))
        log(f"extra engine args: {engine_kwargs(cfg)}")
        llm = LLM(**kw)
        log(f"model loaded in {time.time() - t0:.0f} s")
        ctk = {"enable_thinking": bool(spec.get("thinking"))} if is_qwen3 else None
        # smoke test: if this configuration is pathologically slow, fail now instead of hanging for hours
        first = load_rows(spec["jobs"][0]["inp"])[:16]
        t1 = time.time()
        llm.chat([[{"role": "user", "content": p}] for p in first],
                 SamplingParams(max_tokens=128, temperature=0.0), use_tqdm=False, chat_template_kwargs=ctk)
        dt = time.time() - t1
        log(f"smoke test: 16 prompts x 128 tokens in {dt:.0f} s")
        if dt > 240:
            raise RuntimeError(f"vLLM config too slow ({dt:.0f} s for the smoke test)")
        for j in spec["jobs"]:
            prompts = load_rows(j["inp"])
            temp = j["temperature"]
            sp = SamplingParams(n=j["n"], temperature=temp, top_p=0.95 if temp > 0 else 1.0,
                                max_tokens=j["max_tokens"], seed=42)
            msgs = [[{"role": "user", "content": p}] for p in prompts]
            t1 = time.time()
            res = llm.chat(msgs, sp, use_tqdm=False, chat_template_kwargs=ctk)
            outs = [[c.text for c in r.outputs] for r in res]
            sanity(j["tag"], outs)
            check_language(j["tag"], outs, is_gemma)
            write_rows(j["out"], outs)
            log(f"{j['tag']}: {time.time() - t1:.0f} s")
        return

    dtype = plan_dtype
    log(f"model={model} backend=hf gpus={ngpu} dtype={dtype}")
    # ---- fallback backend: transformers (slower, but works without vLLM)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tdtype = torch.float32 if dtype == "float32" else torch.float16
    # Spread the weights evenly and leave room for activations (device_map="auto" fills GPU 0 first -> OOM).
    mem = {i: "9GiB" for i in range(ngpu)} if ngpu >= 2 else None
    try:
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(model, torch_dtype=tdtype, device_map="auto", max_memory=mem)
    except Exception:  # noqa: BLE001
        from transformers import AutoModelForImageTextToText
        m = AutoModelForImageTextToText.from_pretrained(model, torch_dtype=tdtype, device_map="auto", max_memory=mem)
    m.eval()
    log(f"model loaded in {time.time() - t0:.0f} s")
    extra = {"enable_thinking": bool(spec.get("thinking"))} if is_qwen3 else {}
    for j in spec["jobs"]:
        prompts = load_rows(j["inp"])
        temp, n = j["temperature"], j["n"]
        bs = max(1, 16 // n)                      # fewer prompts per batch when sampling n sequences
        order = sorted(range(len(prompts)), key=lambda k: len(prompts[k]))   # similar lengths -> less padding
        outs_sorted, t1 = [], time.time()
        for i in range(0, len(order), bs):
            texts = [tok.apply_chat_template([{"role": "user", "content": prompts[k]}], tokenize=False,
                                             add_generation_prompt=True, **extra) for k in order[i:i + bs]]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(m.device)
            gk = dict(max_new_tokens=j["max_tokens"], num_return_sequences=n, pad_token_id=tok.pad_token_id)
            gk.update(dict(do_sample=True, temperature=temp, top_p=0.95) if temp > 0 else dict(do_sample=False))
            with torch.no_grad():
                g = m.generate(**enc, **gk)
            dec = tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            outs_sorted += [dec[k:k + n] for k in range(0, len(dec), n)]
        outs = [None] * len(prompts)
        for pos, k in enumerate(order):
            outs[k] = outs_sorted[pos]
        sanity(j["tag"], outs)
        write_rows(j["out"], outs)
        log(f"{j['tag']}: {time.time() - t1:.0f} s")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    main()
