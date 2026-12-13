"""Own generators of synthetic problems (04), their labels, and the metamorphic method check."""
from __future__ import annotations

import random
import re
from fractions import Fraction
from math import gcd

import utils as U

SKILLS = ["F-REDUCE", "N-ROUND", "F-MIXED", "N-DIVREM", "P-PCT", "D-MUL10"]
PCTS = [5, 20, 25, 40, 50, 60, 75]
_UNITS = {"десятків": 10, "сотень": 100, "тисяч": 1000}


def _ints(s: str) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", s)]


def label(skill: str, statement: str) -> str:
    s = statement
    if skill == "N-ROUND":
        n = _ints(s)[0]
        k = next(v for w, v in _UNITS.items() if w in s)
        return str((n + k // 2) // k * k)
    if skill == "F-REDUCE":
        p, q = _ints(s)
        g = gcd(p, q)
        return str(p // g) if "чисельник" in s else str(q // g) if "знаменник" in s else str(g)
    if skill == "F-MIXED":
        p, q = _ints(s)
        return str(p // q) if "цілу" in s else U.normalize_answer(Fraction(p % q, q))
    if skill == "N-DIVREM":
        p, q = _ints(s)
        return str(p // q) if "частку" in s else str(p % q)
    if skill == "P-PCT":
        pct = int(re.search(r"(\d+)%", s).group(1))
        other = [n for n in _ints(s) if n != pct] or [pct]
        x = other[-1]
        if re.search(r"Знайди \d+% від числа|Знижка становить \d+% від ціни\. Скільки|вже пройшли", s):
            return U.normalize_answer(Fraction(x * pct, 100))
        return U.normalize_answer(Fraction(x * 100, pct))
    if skill == "D-MUL10":
        a, op, m = re.search(r"Обчисли: ([\d,]+) ([×:]) (\d+)", s).groups()
        v = Fraction(a.replace(",", "."))
        return U.normalize_answer(v * int(m) if op == "×" else v / int(m), s)
    raise ValueError(skill)


def _fmt_dec(x: Fraction) -> str:
    return U.format_fraction(x, "0,1").replace(".", ",")


def gen_statement(skill: str, rng: random.Random) -> str:
    if skill == "F-REDUCE":
        while True:
            q0 = rng.randint(3, 20)
            p0 = rng.randint(1, q0 - 1)
            if gcd(p0, q0) == 1:
                break
        k = rng.randint(2, max(2, min(20, 240 // q0)))
        p, q = p0 * k, q0 * k
        return rng.choice([
            f"Скороти дріб {p}/{q} повністю. Який чисельник має скорочений дріб?",
            f"Скороти дріб {p}/{q} повністю. Який знаменник має скорочений дріб?",
            f"На яке найбільше число можна скоротити дріб {p}/{q}?",
        ])
    if skill == "N-ROUND":
        unit = rng.choice(list(_UNITS))
        n = int(10 ** rng.uniform(2, 6))
        if rng.random() < 0.3:
            k = _UNITS[unit]
            n = n // k * k + k // 2 + rng.randrange(max(1, k // 10))
        return f"Округли число {n} до {unit}."
    if skill == "F-MIXED":
        q = rng.randint(2, 12)
        while True:
            p = rng.randint(q + 1, 149)
            if p % q:
                break
        return rng.choice([
            f"Виділи цілу частину неправильного дробу {p}/{q}.",
            f"Запиши неправильний дріб {p}/{q} мішаним числом. Яка в нього дробова частина?",
        ])
    if skill == "N-DIVREM":
        q = rng.randint(3, 12)
        p = rng.randint(16, 346)
        return rng.choice([f"Знайди неповну частку від ділення {p} на {q}.", f"Знайди остачу від ділення {p} на {q}."])
    if skill == "P-PCT":
        pct = rng.choice(PCTS)
        step = 100 // gcd(pct, 100)
        whole = step * rng.randint(1, max(1, 900 // step))
        part = whole * pct // 100
        return rng.choice([
            f"Знайди {pct}% від числа {whole}.",
            f"Знайди число, якщо його {pct}% становлять {part}.",
            f"Ціна товару {whole} грн. Знижка становить {pct}% від ціни. Скільки гривень становить знижка?",
            f"Знижка становить {pct}% від ціни, і це {part} грн. Скільки гривень коштував товар без знижки?",
            f"Довжина маршруту {whole} км. Туристи вже пройшли {pct}% маршруту. Скільки кілометрів вони пройшли?",
            f"Туристи пройшли {pct}% маршруту, і це {part} км. Яка довжина всього маршруту в кілометрах?",
        ])
    if skill == "D-MUL10":
        m = rng.choice([10, 100, 1000])
        op = rng.choice(["×", ":"])
        if rng.random() < 0.3:
            a = str(rng.randint(1, 999))
        else:
            d = rng.randint(1, 3)
            a = _fmt_dec(Fraction(rng.randint(1, 99999), 10 ** d))
            if "," not in a:
                a = a + ",5"
        return f"Обчисли: {a} {op} {m}"
    raise ValueError(skill)


def generate(skill: str, n: int, seed: int = 0, exclude: set[str] = frozenset()) -> list[dict]:
    """n unique problems of a skill, none equal to any statement in `exclude`."""
    rng = random.Random(f"{skill}-{seed}")
    out, seen = [], set(exclude)
    tries = 0
    while len(out) < n and tries < n * 50:
        tries += 1
        st = gen_statement(skill, rng)
        if st in seen:
            continue
        seen.add(st)
        out.append({"skill": skill, "statement": st, "answer": label(skill, st)})
    return out


_TOK = re.compile(r"\d+(?:,\d+)?")


def template_of(statement: str) -> str:
    """Mask numbers, keeping integer vs decimal apart (so 926 is never swapped for 25,36)."""
    return _TOK.sub(lambda m: "#,#" if "," in m.group() else "#", statement)


def _code_pattern(tok: str) -> re.Pattern:
    return re.compile(r"(?<![\w.])" + re.escape(tok.replace(",", ".")) + r"(?![\w.])")


def _same_template(skill: str, statement: str, rng: random.Random, tries: int = 400) -> str | None:
    t = template_of(statement)
    for _ in range(tries):
        s = gen_statement(skill, rng)
        if template_of(s) == t:
            return s
    return None


def variants(skill: str, statement: str, code: str, k: int = 8, seed: int = 0):
    """Program variants on fresh numbers of the same template (None: uncheckable, []: hard-coded)."""
    toks = _TOK.findall(statement)
    if len(set(toks)) != len(toks):
        return None
    found = [i for i, t in enumerate(toks) if _code_pattern(t).search(code)]
    if not found:
        return []
    rng = random.Random(f"{seed}-{statement}")
    out = []
    for j in range(k):
        fresh = _same_template(skill, statement, rng)
        if fresh is None:
            return None
        if skill == "N-ROUND" and j == k - 1:
            unit = next(w for w in _UNITS if w in statement)
            kk = _UNITS[unit]
            fresh = f"Округли число {(2 * rng.randint(1, 400)) * kk + kk // 2} до {unit}."
        new = _TOK.findall(fresh)
        if len(new) != len(toks):
            return None
        v_code, v_stmt = code, statement
        for i in found:
            v_code = _code_pattern(toks[i]).sub(f"__V{i}__", v_code)
        for i in found:
            v_code = v_code.replace(f"__V{i}__", new[i].replace(",", "."))
        parts = _TOK.split(statement)
        nums = [new[i] if i in found else toks[i] for i in range(len(toks))]
        v_stmt = "".join(p + (nums[j] if j < len(nums) else "") for j, p in enumerate(parts))
        out.append((v_code, v_stmt, label(skill, v_stmt)))
    return out


def method_check(rows, k: int = 8):
    """Status per (skill, statement, code): pass | fail | hardcoded | unchecked."""
    rows = list(rows)
    plans, flat = [], []
    for skill, statement, code in rows:
        vs = variants(skill, statement, code, k=k) if code else []
        plans.append(vs)
        if vs:
            flat += vs
    res = U.run_many([c for c, _, _ in flat])
    it = iter(zip(flat, res))
    status = []
    for vs in plans:
        if vs is None:
            status.append("unchecked")
            continue
        if not vs:
            status.append("hardcoded")
            continue
        ok = True
        for _ in vs:
            (vc, vst, exp), (good, out) = next(it)
            ok &= good and U.answer_from_tool_output(out, vst) == exp
        status.append("pass" if ok else "fail")
    return status
