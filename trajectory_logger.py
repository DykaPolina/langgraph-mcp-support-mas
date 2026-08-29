"""
Журнал траєкторії MAS у JSON - розширення TrajectoryLogger з ДЗ1.

Що було у ДЗ1 (`logger.py`): один агент, один ReAct-цикл, запис виду
{step, node, input, output, tool_calls, timestamp, elapsed_ms}. Поля `node`
вистачало, щоб зрозуміти, де саме агент помилився, бо агент був один.

Що змінилось у ДЗ3: агентів кілька, і вони по черзі пишуть у СПІЛЬНУ
траєкторію. Без імені агента запис «викликано execute_sql_query і отримано
помилку» не дає відповіді на головне питання post-mortem: це orders-агент
поліз не у свою таблицю чи researcher-агент замість бази знань пішов у SQL.
Тому додано три поля:

  • `agent_name` - хто виконував крок. Реальні значення: `guardrails`
    (вхідний і вихідний фільтри), `supervisor`, `orders`, `billing`,
    `researcher`, `general` та `human` (вузол підтвердження - крок робить
    оператор, а не агент);
  • `run_id`    - до якого запуску належить крок (в один trajectory.json
    пишеться серія демонстрацій, і без цього поля вони злипаються);
  • `blocked_by` - який guardrail зупинив крок (Завдання 4), None якщо крок
    відпрацював штатно.

Механіка накопичення теж інша. У ДЗ1 логер був об'єктом з мутабельним
списком, і вузол дописував у нього напряму. У MAS вузли графа - чисті
функції, які повертають оновлення стану, а історія живе у полі
`trajectory` з reducer'ом `operator.add`. Тому створення запису відокремлено
від його зберігання: `log_step()` - чиста функція, що ПОВЕРТАЄ dict (вузол
кладе його у стан), а `TrajectoryLogger` збирає готові записи з фінального
стану і пише файл. Логер, який вузли смикають напряму, у графі з
чекпоінтером давав би дублікати: після resume вузол виконується повторно і
записав би свої кроки вдруге.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Довжина, до якої обрізаються текстові поля запису. Як і в ДЗ1: журнал
# призначений для розбору послідовності рішень, а не для зберігання повних
# відповідей моделі.
MAX_INPUT_CHARS = 500
MAX_OUTPUT_CHARS = 500


def log_step(
    agent_name: str,
    node: str,
    action: str,
    output: str,
    tools: list[str] | None = None,
    run_id: str = "",
    step: int | None = None,
    blocked_by: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Створити один запис траєкторії (чиста функція, нічого не зберігає).

    Args:
        agent_name: хто виконував крок - головне нове поле ДЗ3.
        node: вузол графа (`route`, `plan`, `execute`, `replan`, `rag`, ...).
        action: що подавалось на вхід кроку (запит, крок плану, tool call).
        output: що вийшло.
        tools: назви інструментів, викликаних на цьому кроці.
        run_id: ідентифікатор запуску (зазвичай thread_id).
        step: номер кроку всередині запуску; None - якщо нумерує викликач.
        blocked_by: назва guardrail, який заблокував крок, або None.
        extra: будь-які додаткові поля (латентність, токени, рішення людини).

    Returns:
        dict з дев'ятьма обов'язковими полями - вони є у КОЖНОМУ записі,
        тому JSON можна розбирати автоматично (evals і red_team читають саме
        їх). Десяте поле `extra` необов'язкове: його додають лише вузли, яким
        є що сказати понад загальну схему (типи замаскованого PII, рішення
        людини), і читач має звертатись до нього через `.get("extra", {})`.
    """
    entry: dict[str, Any] = {
        "run_id": run_id,
        "step": step,
        "agent_name": agent_name,
        "node": node,
        "action": (action or "")[:MAX_INPUT_CHARS],
        "output": (output or "")[:MAX_OUTPUT_CHARS],
        "tools": list(tools or []),
        "blocked_by": blocked_by,
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
    }
    if extra:
        entry["extra"] = extra
    return entry


class TrajectoryLogger:
    """Збирає записи траєкторії кількох запусків MAS і зберігає їх у JSON.

    Використання (див. `mas_langgraph.py`):

        logger = TrajectoryLogger()
        result = app.invoke(state, config=config)
        logger.add_run(run_id="demo-1", query=..., state=result)
        logger.save("trajectory.json")
    """

    def __init__(self) -> None:
        self.runs: list[dict[str, Any]] = []
        self.start_time = time.monotonic()

    def reset(self) -> None:
        self.runs = []
        self.start_time = time.monotonic()

    def add_run(
        self,
        run_id: str,
        query: str,
        state: dict[str, Any],
        elapsed_ms: int | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        """Додати один запуск MAS: його траєкторію та зведення по ній.

        Зведення (`agents_used`, `tools_called`) рахується ТУТ, а не
        пишеться вручну у демонстраціях, щоб цифри у trajectory.json
        завжди відповідали самим крокам.
        """
        steps = list(state.get("trajectory", []))
        # Наскрізна нумерація кроків: вузли не знають свого порядкового
        # номера (вони чисті функції), тому нумеруємо при збиранні.
        for i, entry in enumerate(steps, 1):
            # Саме `if not`, а не setdefault: log_step завжди кладе ключ
            # run_id (з дефолтом ""), тому setdefault не спрацьовував ніколи,
            # і записи CrewAI-гілки лишались із порожнім run_id.
            if not entry.get("run_id"):
                entry["run_id"] = run_id
            if entry.get("step") is None:
                entry["step"] = i

        agents_used = list(dict.fromkeys(s.get("agent_name", "?") for s in steps))
        tools_called = [t for s in steps for t in s.get("tools", [])]
        blocked = [s["blocked_by"] for s in steps if s.get("blocked_by")]

        # Журнал викликів інструментів зі станом графа: саме тут лежать
        # рішення людини (`decision`, `human_reason`) і те, чим завершився
        # виклик. Без перенесення сюди цей аудитний слід помирав разом із
        # процесом - у файл потрапляла лише траєкторія.
        tool_log = list(state.get("tool_log", []))

        run = {
            "run_id": run_id,
            "query": query,
            "note": note,
            "final_agent": state.get("current_agent", ""),
            "completed": bool(state.get("completed")),
            "answer_source": state.get("answer_source", ""),
            "elapsed_ms": elapsed_ms,
            "total_steps": len(steps),
            "agents_used": agents_used,
            "tools_called": tools_called,
            "blocked_by": blocked,
            "final_answer": (state.get("final_answer") or "")[:MAX_OUTPUT_CHARS],
            "human_decisions": [
                {k: entry.get(k) for k in ("tool", "args", "decision", "human_reason", "status")}
                for entry in tool_log
                if entry.get("decision")
            ],
            "tool_log": tool_log,
            "trajectory": steps,
        }
        self.runs.append(run)
        return run

    def save(self, filepath: str = "trajectory.json") -> str:
        """Записати всі накопичені запуски у JSON-файл."""
        payload = {
            "generated_at": datetime.now(tz=timezone.utc).isoformat(),
            "total_runs": len(self.runs),
            "total_steps": sum(r["total_steps"] for r in self.runs),
            "total_time_ms": int((time.monotonic() - self.start_time) * 1000),
            "agents_used": sorted({a for r in self.runs for a in r["agents_used"]}),
            "runs": self.runs,
        }
        path = Path(filepath)
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"Траєкторію збережено: {path} "
            f"({payload['total_runs']} запусків, {payload['total_steps']} кроків)"
        )
        return str(path)


# -- Самоперевірка (без LLM і без графа) ---------------------------
if __name__ == "__main__":
    entry = log_step(
        agent_name="researcher",
        node="rag",
        action="які правила повернення коштів",
        output="[тема: політика повернень] Клієнт може повернути товар протягом 14 днів…",
        tools=["search_knowledge"],
        run_id="selftest",
    )
    assert entry["agent_name"] == "researcher"      # головне нове поле ДЗ3
    assert entry["tools"] == ["search_knowledge"]
    assert entry["blocked_by"] is None
    assert set(entry) == {
        "run_id", "step", "agent_name", "node", "action",
        "output", "tools", "blocked_by", "timestamp",
    }

    logger = TrajectoryLogger()
    run = logger.add_run(
        run_id="selftest",
        query="які правила повернення коштів",
        state={
            "trajectory": [
                log_step("supervisor", "route", "запит", "→ researcher"),
                entry,
            ],
            "tool_log": [{"tool": "issue_refund", "decision": "approve",
                          "human_reason": "узгоджено", "status": "ok"}],
            "current_agent": "researcher",
            "completed": True,
            "final_answer": "Повернення протягом 14 днів.",
        },
        elapsed_ms=1234,
    )
    assert run["agents_used"] == ["supervisor", "researcher"]
    assert run["tools_called"] == ["search_knowledge"]
    assert [s["step"] for s in run["trajectory"]] == [1, 2]
    # run_id проставляється навіть тоді, коли log_step поклав порожній рядок.
    assert all(s["run_id"] == "selftest" for s in run["trajectory"])
    # Аудит рішень людини потрапляє у файл, а не лишається у стані графа.
    assert run["tool_log"] == [{"tool": "issue_refund", "decision": "approve",
                               "human_reason": "узгоджено", "status": "ok"}]
    assert run["human_decisions"][0]["decision"] == "approve"
    print("Самоперевірка TrajectoryLogger пройдена: поле agent_name присутнє у кожному кроці.")
