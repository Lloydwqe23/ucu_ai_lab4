"""Generation backends (vLLM for the Qwen3 teacher, Unsloth for Gemma 3 on a T4) and on-disk caching."""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path


os.environ.setdefault("VLLM_LOGGING_LEVEL", "ERROR")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")


def _fix_cutlass_path():
    """Make `cutlass` importable after `pip install vllm` in a running kernel."""
    import sys

    try:
        import cutlass
        return
    except ImportError:
        pass
    try:
        import nvidia_cutlass_dsl

        path = os.path.join(nvidia_cutlass_dsl.__path__[0], "dsl_packages")
        if path not in sys.path:
            sys.path.insert(0, path)
    except ImportError:
        print("nvidia-cutlass-dsl not installed: run `!pip install nvidia-cutlass-dsl` and restart the session")


MODELS = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
    "qwen": "Qwen/Qwen3-4B-Instruct-2507",
}
SEED = 42
MODE = os.environ.get("HW4_MODE", "fp16")


class Lazy:
    """Load the model only when a generation is actually needed."""

    def __init__(self, model: str, **kw):
        self.model, self.kw, self.llm = model, kw, None

    def get(self):
        if self.llm is None:
            if MODE == "unsloth":
                self.llm = load_unsloth(self.model)
            else:
                self.llm = load_vllm(self.model, mode=MODE, **self.kw)
        return self.llm

    def free(self):
        if self.llm is not None:
            if isinstance(self.llm, tuple):
                import torch
                self.llm = None
                gc.collect()
                torch.cuda.empty_cache()
            else:
                free(self.llm)
            self.llm = None


def _allow_gemma3_fp16():
    """Lift vLLM fp16 block for Gemma 3 (T4 has no bf16); outputs are checked by `probe`."""
    import importlib

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    patched = False
    for mod_name in ("vllm.config.model", "vllm.config"):
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        for name in dir(mod):
            obj = getattr(mod, name)
            if "FLOAT16" in name.upper() and isinstance(obj, dict):
                for k in [k for k in obj if str(k).startswith("gemma3")]:
                    obj.pop(k)
                    patched = True
    return patched


def load_vllm(model: str, mode: str = "fp16", max_model_len: int = 3072, gpu_mem: float = 0.88,
              enable_lora: bool = False, max_lora_rank: int = 64, **kw):
    """Load a vLLM engine in fp16, or fp32 with CPU offload."""
    _fix_cutlass_path()
    if mode == "fp16":
        print("gemma3 fp16 block lifted:", _allow_gemma3_fp16())
        dtype, extra_kw = "float16", {}
    else:
        dtype, extra_kw = "float32", dict(cpu_offload_gb=kw.pop("cpu_offload_gb", 6))
        max_model_len = min(max_model_len, 2048)
    from vllm import LLM

    extra = dict(enable_lora=True, max_lora_rank=max_lora_rank) if enable_lora else {}
    args = dict(model=MODELS.get(model, model), dtype=dtype, max_model_len=max_model_len,
                gpu_memory_utilization=gpu_mem, seed=SEED, **extra_kw, **extra, **kw)
    if "gemma" not in args["model"].lower() and "mamay" not in args["model"].lower():
        return LLM(**args)
    try:
        return LLM(**args, language_model_only=True)
    except TypeError:
        return LLM(**args, limit_mm_per_prompt={"image": 0})


def probe(llm, df, chat_fn, extract, n: int = 32, max_tokens: int = 512) -> tuple[float, float]:
    """Quick health check on n val problems: (garbled rate, accuracy)."""
    sub = df.head(n)
    outs = generate(llm, [chat_fn(statement=r.statement, skill=r.skill, row_id=r.id) for r in sub.itertuples()],
                    max_tokens=max_tokens)
    bad = sanity_check(outs, "probe")
    acc = sum(extract(o[0], r.statement) == r.answer for o, r in zip(outs, sub.itertuples())) / len(sub)
    print(f"probe accuracy on {len(sub)}: {acc:.2f}\n--- sample ---\n{outs[0][0][:400]}")
    return bad, acc


def generate(llm, chats, temperature: float = 0.0, max_tokens: int = 512, n: int = 1, top_p: float = 1.0,
             stop=None, lora_request=None, seed: int = SEED, chat_template_kwargs=None) -> list[list[str]]:
    """chats: list of message lists -> list (per prompt) of n completions."""
    if isinstance(llm, Lazy):
        llm = llm.get()
    if isinstance(llm, tuple):
        return generate_hf(llm, chats, max_tokens=max_tokens, temperature=temperature, top_p=top_p, n=n)
    from vllm import SamplingParams

    sp = SamplingParams(temperature=temperature, top_p=top_p, max_tokens=max_tokens, n=n, stop=stop,
                        seed=seed if temperature > 0 else None)
    kw = {"chat_template_kwargs": chat_template_kwargs} if chat_template_kwargs else {}
    outs = llm.chat(chats, sp, use_tqdm=True, lora_request=lora_request, **kw)
    return [[c.text for c in o.outputs] for o in outs]


def free(llm):
    """Best-effort release of a vLLM engine so a second model fits."""
    import torch

    try:
        from vllm.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel

        destroy_model_parallel()
        destroy_distributed_environment()
    except Exception:
        pass
    try:
        del llm.llm_engine
    except Exception:
        pass
    del llm
    gc.collect()
    torch.cuda.empty_cache()


LOAD_4BIT = True


def load_unsloth(model: str, max_seq_length: int = 3072, load_in_4bit: bool | None = None):
    """Load a 4-bit Unsloth model (Gemma 3 computes in fp32 on a T4)."""
    import torch
    from unsloth import FastModel

    load_in_4bit = LOAD_4BIT if load_in_4bit is None else load_in_4bit
    m, tok = FastModel.from_pretrained(MODELS.get(model, model), max_seq_length=max_seq_length,
                                       load_in_4bit=load_in_4bit, dtype=None, full_finetuning=False)
    FastModel.for_inference(m)
    dmap = getattr(m, "hf_device_map", {}) or {}
    offloaded = sorted({str(v) for v in dmap.values()} & {"cpu", "disk"})
    print(f"[unsloth] {model}: 4bit={load_in_4bit} dtype={next(m.parameters()).dtype} "
          f"gpu_mem={torch.cuda.memory_allocated() / 2**30:.1f} GiB" + (f"  OFFLOADED to {offloaded}: slow!" if offloaded else ""))
    return m, tok


TOKEN_BUDGET = 24576


def generate_hf(model_tok, chats, max_tokens: int = 512, batch_size: int = 48, temperature: float = 0.0,
                top_p: float = 1.0, n: int = 1, seed: int = SEED):
    """Batched HF/Unsloth generation; halves the batch on CUDA OOM."""
    import torch
    from tqdm.auto import tqdm

    m, tok = model_tok
    tok = getattr(tok, "tokenizer", tok)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eos = [tok.eos_token_id] + [i for i in [tok.convert_tokens_to_ids("<end_of_turn>")] if isinstance(i, int) and i >= 0]
    texts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chats]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    res = [None] * len(texts)
    bs = max(1, min(batch_size, TOKEN_BUDGET // max_tokens) // n)
    torch.manual_seed(seed)
    kw = dict(do_sample=True, temperature=temperature, top_p=top_p) if temperature > 0 else dict(do_sample=False)
    pbar = tqdm(total=len(order), desc=f"generate (bs={bs}, n={n})")
    pos = 0
    while pos < len(order):
        idx = order[pos:pos + bs]
        enc = out = None
        try:
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(m.device)
            with torch.no_grad():
                out = m.generate(**enc, max_new_tokens=max_tokens, num_return_sequences=n, eos_token_id=eos,
                                 pad_token_id=tok.pad_token_id, **kw)
        except torch.cuda.OutOfMemoryError:
            enc = out = None
            gc.collect()
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            pbar.set_description(f"generate (OOM -> bs={bs}, n={n})")
            continue
        dec = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for j, i in enumerate(idx):
            res[i] = dec[j * n:(j + 1) * n]
        del out, enc
        pos += len(idx)
        pbar.update(len(idx))
    pbar.close()
    torch.cuda.empty_cache()
    return res


def _read_cache(path: Path) -> dict:
    d = {}
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                d[r["id"]] = r["out"]
            except json.JSONDecodeError:
                pass
    return d


def cached(path: Path, ids, fn):
    """Run fn() once and cache {id: completions} as jsonl."""
    path = Path(path)
    d = _read_cache(path)
    if d and set(ids) <= set(d):
        return [d[i] for i in ids]
    outs = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for i, o in zip(ids, outs):
            f.write(json.dumps({"id": i, "out": o}, ensure_ascii=False) + "\n")
    return outs


def cached_generate(path: Path, ids, llm, chats, chunk: int = 64, **gen_kw):
    """Like generate(), but appends results to `path` every `chunk` prompts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raw = path.read_text(encoding="utf-8")
        if raw and not raw.endswith("\n"):
            path.write_text(raw[: raw.rfind("\n") + 1], encoding="utf-8")
    done = _read_cache(path)
    todo = [k for k, i in enumerate(ids) if i not in done]
    if todo:
        print(f"{path.name}: {len(ids) - len(todo)}/{len(ids)} cached, generating {len(todo)}")
    for b in range(0, len(todo), chunk):
        part = todo[b:b + chunk]
        outs = generate(llm, [chats[k] for k in part], **gen_kw)
        with path.open("a", encoding="utf-8") as f:
            for k, o in zip(part, outs):
                f.write(json.dumps({"id": ids[k], "out": o}, ensure_ascii=False) + "\n")
                done[ids[k]] = o
    return [done[i] for i in ids]


def sanity_check(outs: list[list[str]], name: str = "") -> float:
    """Share of empty / garbled completions (fp16 overflow symptom)."""
    import re

    from collections import Counter

    def garbled(c: str) -> bool:
        if len(c.strip()) == 0 or re.search(r"(<pad>|<unused\d+>|\ufffd)", c):
            return True
        words = c.split()
        return len(words) >= 20 and Counter(words).most_common(1)[0][1] / len(words) > 0.5

    flat = [c for o in outs for c in o]
    bad = sum(garbled(c) for c in flat)
    rate = bad / max(1, len(flat))
    msg = f"[{name}] empty/garbled: {bad}/{len(flat)} ({rate:.1%})"
    print(msg + ("  <-- WARNING: likely fp16 overflow; set L.MODE = \"unsloth\" or \"fp32\"" if rate > 0.02 else ""))
    return rate
