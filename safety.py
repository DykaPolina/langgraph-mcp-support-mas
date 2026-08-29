"""
Захисні механізми агента: max_steps, тайм-аут, детекція зациклення.

Перевикористано з ДЗ1 (Завдання 3) без змін у логіці. Змінилась лише
область дії: у ДЗ1 ці ліміти охоплювали одного агента, у MAS вони
застосовуються ОКРЕМО до кожного агента-вузла (у orders- та
researcher-агентів - на ReAct-цикл, у billing-агента - на цикл
executor → replanner). Спільний ліміт на весь граф був би гіршим: один
«балакучий» агент зʼїдав би бюджет кроків усіх інших.

Разом із rate-limit guardrail (guardrails.py) ці ліміти закривають
ASI08 (Cascading Failures): max_steps обмежує один запуск, rate-limit -
серію запусків однієї сесії.
"""

import concurrent.futures
import hashlib
import json
import time
from typing import Any, Callable

# ── Конфігурація за замовчуванням ─────────────────────────────────
MAX_STEPS = 10          # максимальна кількість ітерацій циклу agent -> tools
TIMEOUT_SECONDS = 60.0  # "м'який" тайм-аут: перевіряється у вузлі agent між кроками
HARD_TIMEOUT_BUFFER = 20.0  # запас часу для "жорсткого" тайм-ауту поверх м'якого


class LoopDetector:
    """Детекція зациклення agent - повторюваних tool calls з однаковими аргументами.

    На відміну від найпростішого варіанту, що зберігає стан всередині
    об'єкта, тут історія викликів передається явно (список хешів)
    з graph state - це узгоджується з функціональною моделлю LangGraph,
    де вузли не повинні мати прихований мутабельний стан між викликами
    графа (інакше два паралельні прогони агента "заважали б" один одному).
    """

    def __init__(self, max_repeats: int = 3):
        self.max_repeats = max_repeats

    @staticmethod
    def hash_call(tool_name: str, args: dict[str, Any]) -> str:
        """Стабільний хеш виклику tool (назва + аргументи)."""
        payload = json.dumps({"name": tool_name, "args": args}, sort_keys=True, ensure_ascii=False)
        return hashlib.md5(payload.encode("utf-8")).hexdigest()

    def is_looping(self, history: list[str]) -> bool:
        """True, якщо останні max_repeats викликів у history ідентичні."""
        if len(history) < self.max_repeats:
            return False
        last_n = history[-self.max_repeats:]
        return len(set(last_n)) == 1


def run_with_timeout(fn: Callable[[], Any], timeout_seconds: float) -> tuple[bool, Any]:
    """Жорсткий тайм-аут поверх усього виконання графа.

    "М'який" тайм-аут (TIMEOUT_SECONDS) перевіряється всередині вузла agent
    між кроками ReAct-циклу і дозволяє агенту гарно завершитись з частковою
    відповіддю. Але якщо, наприклад, окремий виклик LLM "зависне" (мережева
    проблема), м'яка перевірка між кроками не спрацює - для цього потрібен
    жорсткий тайм-аут на рівні всього виконання, реалізований тут через
    ThreadPoolExecutor.result(timeout=...).

    Returns:
        (timed_out, result_or_none)
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(fn)
        try:
            return False, future.result(timeout=timeout_seconds)
        except concurrent.futures.TimeoutError:
            return True, None


def elapsed_seconds(start_time: float) -> float:
    return time.monotonic() - start_time


def format_timeout(seconds: float) -> str:
    """Людяно відформатувати тайм-аут: мілісекунди для дуже малих значень
    (напр. 0.001 с -> "1 мс"), інакше секунди без зайвих нулів."""
    if seconds < 1:
        return f"{seconds * 1000:.0f} мс"
    if seconds == int(seconds):
        return f"{int(seconds)} с"
    return f"{seconds:g} с"
