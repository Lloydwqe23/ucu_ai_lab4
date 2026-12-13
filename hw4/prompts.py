"""Prompt builders; few-shot demos use only train fields."""
from __future__ import annotations

import pandas as pd

ANSWER_RULE = (
    "Відповідь запиши числом: ціле без пробілів (1220), десятковий дріб через крапку (17.7), "
    "звичайний дріб як a/b у нескоротному вигляді (9/10). Без одиниць вимірювання."
)

SYS_DIRECT = (
    "Ти вчитель математики 5 класу. Дай лише остаточну відповідь у форматі «Відповідь: <число>». "
    + ANSWER_RULE
)
SYS_COT = (
    "Ти вчитель математики 5 класу. Розв'яжи задачу крок за кроком, обчислюючи акуратно "
    "(багатоцифрові дії виконуй стовпчиком, по розрядах). В останньому рядку напиши «Відповідь: <число>». "
    + ANSWER_RULE
)
SYS_PLAN = (
    "Ти вчитель математики 5 класу. Спочатку коротко склади план: що відомо, що треба знайти, які дії потрібні. "
    "Потім виконай план крок за кроком, перевіряючи кожне обчислення. В останньому рядку напиши «Відповідь: <число>». "
    + ANSWER_RULE
)
SYS_CODE = (
    "Ти вчитель математики 5 класу, який розв'язує задачі за допомогою Python. "
    "Прочитай задачу, коротко поясни, які дії потрібні, і напиши один блок коду ```python ... ```, "
    "який обчислює відповідь і друкує її через print(). Для дробів використовуй Fraction "
    "(вже імпортовано, як і math, gcd, lcm); десяткові числа з умови записуй як Fraction('41.15'). "
    "Друкуй лише одне число. Не обчислюй відповідь сам, її обчислить код."
)


def _user(statement: str) -> str:
    return f"Задача: {statement}"


def _chat(system: str, statement: str, shots: list[tuple[str, str]] = ()):
    """Gemma has no system role; prepend it to the first user turn."""
    msgs = []
    for i, (q, a) in enumerate(shots):
        msgs.append({"role": "user", "content": (system + "\n\n" if i == 0 else "") + _user(q)})
        msgs.append({"role": "assistant", "content": a})
    first = not shots
    msgs.append({"role": "user", "content": (system + "\n\n" if first else "") + _user(statement)})
    return msgs


def direct(statement: str, **_):
    return _chat(SYS_DIRECT, statement)


def cot(statement: str, **_):
    return _chat(SYS_COT, statement)


def plan_solve(statement: str, **_):
    return _chat(SYS_PLAN, statement)


def code(statement: str, **_):
    return _chat(SYS_CODE, statement)


def _shot_text(row) -> str:
    steps = list(row["steps"]) if isinstance(row["steps"], list) else []
    s = ("Проміжні результати: " + ", ".join(steps) + ".\n") if steps else ""
    return s + f"Відповідь: {row['answer']}"


class FewShot:
    """k demonstrations of the *same skill* sampled from the train part."""

    def __init__(self, train_part: pd.DataFrame, k: int = 3, seed: int = 42, system: str = SYS_COT,
                 shot_fn=_shot_text):
        self.by_skill = {s: g for s, g in train_part.groupby("skill")}
        self.k, self.seed, self.system, self.shot_fn = k, seed, system, shot_fn

    def __call__(self, statement: str, skill: str, row_id: str = "", **_):
        pool = self.by_skill[skill]
        pool = pool[pool["id"] != row_id]
        demo = pool.sample(min(self.k, len(pool)), random_state=self.seed)
        shots = [(r.statement, self.shot_fn(r._asdict() if hasattr(r, "_asdict") else r)) for r in demo.itertuples()]
        return _chat(self.system, statement, shots)


def build_prompts(df: pd.DataFrame, fn) -> list[list[dict]]:
    return [fn(statement=r.statement, skill=r.skill, row_id=r.id) for r in df.itertuples()]
