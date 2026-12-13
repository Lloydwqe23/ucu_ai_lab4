"""Shared helpers: data, val split, answer formatting, code execution, evaluation, submissions."""
from __future__ import annotations

import json
import re
from fractions import Fraction
from pathlib import Path

import pandas as pd

SEED = 42
VAL_FRAC = 0.2


def load_data(data_dir: str | Path):
    data_dir = Path(data_dir)
    train = pd.read_csv(data_dir / "train.csv", dtype={"answer": str, "id": str})
    test = pd.read_csv(data_dir / "test.csv", dtype={"id": str})
    sample = pd.read_csv(data_dir / "sample_submission.csv", dtype={"id": str})
    for df in (train, test):
        for col in ("steps", "hints", "typical_errors"):
            if col in df.columns:
                df[col] = df[col].fillna("[]").map(json.loads)
    return train, test, sample


def make_val_split(train: pd.DataFrame, val_frac: float = VAL_FRAC, seed: int = SEED):
    """Fixed split stratified by skill."""
    from sklearn.model_selection import train_test_split

    tr_idx, va_idx = train_test_split(
        train.index, test_size=val_frac, random_state=seed, stratify=train["skill"]
    )
    return train.loc[tr_idx].reset_index(drop=True), train.loc[va_idx].reset_index(drop=True)


def load_split(train: pd.DataFrame, val_ids_path: str | Path):
    """Use the saved val_ids.csv (created in 00_eda) so every notebook shares it."""
    val_ids = set(pd.read_csv(val_ids_path, dtype=str)["id"])
    is_val = train["id"].isin(val_ids)
    return train[~is_val].reset_index(drop=True), train[is_val].reset_index(drop=True)


_DEC_IN_STATEMENT = re.compile(r"\d[.,]\d")


def statement_has_decimal(statement: str) -> bool:
    return bool(_DEC_IN_STATEMENT.search(statement or ""))


def _is_terminating(fr: Fraction) -> bool:
    d = fr.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    return d == 1


def format_fraction(value: Fraction, statement: str = "") -> str:
    """Write an exact value in the competition's canonical format."""
    if value.denominator == 1:
        return str(value.numerator)
    if statement_has_decimal(statement) and _is_terminating(value):
        sign = "-" if value < 0 else ""
        v = abs(value)
        k = 0
        while (v * 10**k).denominator != 1:
            k += 1
        digits = str((v * 10**k).numerator).rjust(k + 1, "0")
        s = f"{digits[:-k]}.{digits[-k:]}".rstrip("0").rstrip(".")
        return sign + s
    return f"{value.numerator}/{value.denominator}"


_NUM = r"-?\d+(?:[   ]\d{3})*(?:[.,]\d+)?(?:\s*/\s*\d+)?"


def parse_number(s: str) -> Fraction | None:
    """'1 220', '17,7', '3.50', '9/10', '2 1/2' (mixed) -> Fraction."""
    if s is None:
        return None
    s = str(s).strip().replace("−", "-").replace(" ", " ").replace(" ", " ")
    s = s.rstrip(".")
    m = re.fullmatch(r"(-?\d+)\s+(\d+)\s*/\s*(\d+)", s)
    if m:
        whole, num, den = map(int, m.groups())
        if den == 0:
            return None
        sign = -1 if whole < 0 else 1
        return Fraction(whole) + sign * Fraction(num, den)
    s = re.sub(r"(?<=\d)[ ](?=\d{3}\b)", "", s)
    s = s.replace(",", ".").replace(" ", "")
    try:
        if "/" in s:
            a, b = s.split("/")
            return Fraction(Fraction(a), Fraction(b)) if Fraction(b) != 0 else None
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def normalize_answer(raw, statement: str = "") -> str | None:
    fr = raw if isinstance(raw, Fraction) else parse_number(raw)
    return None if fr is None else format_fraction(fr, statement)


_ANS_RE = re.compile(r"Відповідь\s*[:：]?\s*\**\s*(?:\$|\\\(|\\boxed\{)?\s*(" + _NUM + ")", re.I)
_ANY_NUM_RE = re.compile(_NUM)


def extract_answer(text: str, statement: str = "", fallback: str = "0") -> str:
    """Take the number after the last 'Відповідь:'; else the last number in the text."""
    text = text or ""
    hits = _ANS_RE.findall(text)
    cand = hits[-1] if hits else None
    if cand is None:
        nums = _ANY_NUM_RE.findall(text)
        cand = nums[-1] if nums else None
    out = normalize_answer(cand, statement) if cand is not None else None
    return out if out is not None else fallback


_CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
_PRELUDE = "from fractions import Fraction\nimport math\nfrom math import gcd, lcm\n"


def extract_code(text: str) -> str | None:
    blocks = _CODE_BLOCK.findall(text or "")
    if blocks:
        return blocks[-1]

    m = re.search(r"```(?:python|py)?\s*\n(.*)", text or "", re.S)
    return m.group(1) if m else None


def _exec_worker(args):
    """Execute one program in a fresh namespace with a timeout; return (ok, stdout or error)."""
    import contextlib
    import io
    import signal

    code, timeout = args

    def _alarm(*_):
        raise TimeoutError("timeout")

    signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(_PRELUDE + code, "<model>", "exec"), {"__name__": "__main__"})
        return True, buf.getvalue().strip()[-2000:]
    except BaseException as e:
        return False, f"{type(e).__name__}: {e}"[:200]
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def _limit_worker(cpu_seconds: int):
    """Pool initializer: hard CPU-time cap."""
    import resource

    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
    except (ValueError, OSError):
        pass


def run_many(codes: list[str | None], timeout: float = 3.0, workers: int | None = None):
    """Run model programs in a forkserver pool with soft and hard timeouts; never hangs."""
    import multiprocessing as mp
    import time

    uniq = sorted({c for c in codes if c})
    workers = workers or max(2, mp.cpu_count())


    ctx = mp.get_context("forkserver")
    res = {}

    pool = ctx.Pool(workers, initializer=_limit_worker, initargs=(int(timeout) * 2 + 2,), maxtasksperchild=200)
    try:
        jobs = [(c, pool.apply_async(_exec_worker, ((c, timeout),))) for c in uniq]
        hard = timeout + 10
        for c, j in jobs:
            t0 = time.time()
            while True:
                try:
                    res[c] = j.get(timeout=0.5)
                    break
                except mp.TimeoutError:
                    if time.time() - t0 > hard and not j.ready():
                        res[c] = (False, "timeout (killed)")
                        break
    finally:
        pool.terminate()
        pool.join()
    return [res[c] if c else (False, "no code") for c in codes]


def answer_from_tool_output(stdout: str, statement: str = "") -> str | None:
    lines = [l for l in (stdout or "").splitlines() if l.strip()]
    if not lines:
        return None
    nums = _ANY_NUM_RE.findall(lines[-1])
    if not nums:
        return None
    raw = nums[-1].replace(",", ".")
    fr = parse_number(raw)

    if fr is not None and "." in raw and len(raw.split(".")[1]) >= 10:
        fr = fr.limit_denominator(10**7)
    return normalize_answer(fr, statement) if fr is not None else None


def text_answers(outs, statements):
    """[[completion, ...] per problem] -> [[answer|None, ...] per problem] (from 'Відповідь:')."""
    return [[extract_answer(c, s, fallback=None) for c in o] for o, s in zip(outs, statements)]


def code_answers(outs, statements):
    """Execute every completion's code block."""
    statements = list(statements)
    flat = [(i, c) for i, o in enumerate(outs) for c in o]
    res = run_many([extract_code(c) for _, c in flat])
    ans, status = [[] for _ in outs], [[] for _ in outs]
    for (i, _), (ok, out) in zip(flat, res):
        a = answer_from_tool_output(out, statements[i]) if ok else None
        ans[i].append(a)
        status[i].append("ok" if a is not None else ("no_code" if out == "no code" else "exec_error" if not ok else "no_number"))
    return ans, status


def majority_vote(answers: list[str | None], fallback: str = "0") -> str:
    from collections import Counter

    c = Counter(a for a in answers if a is not None)
    return c.most_common(1)[0][0] if c else fallback


def evaluate(df: pd.DataFrame, pred_col: str = "pred") -> dict:
    ok = df[pred_col].astype(str) == df["answer"].astype(str)
    return {"accuracy": ok.mean(), "n": len(df)}


def per_skill(df: pd.DataFrame, pred_cols: list[str]) -> pd.DataFrame:
    out = {}
    for c in pred_cols:
        out[c] = (df[c].astype(str) == df["answer"].astype(str)).groupby(df["skill"]).mean()
    res = pd.DataFrame(out)
    res.insert(0, "n", df.groupby("skill").size())
    return res.sort_values(pred_cols[-1])


def match_typical_error(row, pred_col: str = "pred") -> str | None:
    """Which known misconception (from typical_errors) the wrong prediction matches."""
    for e in row.get("typical_errors") or []:
        if str(e.get("value")) == str(row[pred_col]):
            return e.get("id")
    return None


def read_results(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"notebook": str})


def log_result(path: str | Path, notebook: str, model: str, strategy: str, acc: float, **extra):
    """Append one val result to outputs/results.csv (the master table for the report)."""
    path = Path(path)
    row = pd.DataFrame([{"notebook": notebook, "model": model, "strategy": strategy, "val_acc": round(acc, 4), **extra}])
    if path.exists():
        old = read_results(path)
        old = old[~((old.notebook == notebook) & (old.model == model) & (old.strategy == strategy))]
        row = pd.concat([old, row], ignore_index=True)
    row.to_csv(path, index=False)
    return row


def make_submission(test: pd.DataFrame, preds, sample: pd.DataFrame, path: str | Path):
    sub = pd.DataFrame({"id": test["id"].values, "answer": list(preds)})
    sub["answer"] = sub["answer"].fillna("0").astype(str).replace({"": "0", "None": "0"})
    sub = sample[["id"]].merge(sub, on="id", how="left")
    sub["answer"] = sub["answer"].fillna("0")
    assert len(sub) == len(sample) and sub["id"].is_unique
    sub.to_csv(path, index=False)
    return sub
