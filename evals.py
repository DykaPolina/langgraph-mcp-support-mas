"""
Scenario-based evals для MAS (Завдання 5).

Це розширення тест-кейсів з ДЗ1 (`test_results.json`). Там перевірявся один
агент: правильний інструмент - правильна відповідь. Тут перевіряється СИСТЕМА,
тому у кожного сценарію три групи очікувань:

  • маршрутизація - чи потрапив запит до потрібного агента (у ДЗ1 такого
    питання не існувало взагалі);
  • інструменти  - чи викликано те, чим задача розвʼязується, і чи НЕ
    викликано зайвого;
  • відповідь    - чи є у ній конкретні факти, які мали бути (числа з даних
    або з бази знань), а не правдоподібний переказ.

Перевірка відповіді свідомо НЕ через LLM-суддю: критерії тут фактологічні
(«у відповіді має бути 5 днів затримки», «має бути поріг 30 000»), і
детермінована перевірка ключових фактів чесніша за оцінку моделі, яка
приймає й гарно сформульовану помилку. Ціна питання - критерії треба
формулювати вручну, зате результат відтворюваний і не коштує токенів.

Запуск:  python evals.py            → eval_results.json
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from langgraph.types import Command

import observability
from mas_langgraph import build_mas, get_interrupt_payload, run_query

RESULTS_FILE = str(Path(__file__).parent / "eval_results.json")


def contains_all(text: str, *needles: str) -> bool:
    """Чи є у тексті всі підрядки (без урахування регістру)."""
    low = (text or "").lower()
    return all(n.lower() in low for n in needles)


def contains_any(text: str, *needles: str) -> bool:
    low = (text or "").lower()
    return any(n.lower() in low for n in needles)


def has_number(text: str, number: str) -> bool:
    """Чи є у тексті число - з урахуванням пробілів і крапок як роздільників.

    Модель пише «32 000», «32000» та «32.000» - для перевірки факту це те
    саме число, і сценарій не має падати через форматування.
    """
    normalized = re.sub(r"[\s .,]", "", text or "")
    return re.sub(r"[\s .,]", "", number) in normalized


# ==================================================================
#                           Сценарії
# ==================================================================
# Кожен сценарій: що питаємо, кого чекаємо, чим має скористатись і які факти
# мають бути у відповіді. `resume` - рішення людини для сценаріїв з HITL.
SCENARIOS: list[dict[str, Any]] = [
    {
        "scenario_id": "EVAL-01",
        "type": "simple",
        "query": "Де моє замовлення номер 7? Воно мало приїхати на початку липня.",
        "expected_behavior": (
            "supervisor → orders; виклик MCP-інструмента get_order_status; "
            "у відповіді - факт затримки на 5 днів"
        ),
        "expected_agent": "orders",
        "required_tools": ["get_order_status"],
        "check_answer": lambda a, _agent: has_number(a, "5") and contains_any(a, "затрим", "пізніше"),
    },
    {
        "scenario_id": "EVAL-02",
        "type": "multi-step",
        "query": (
            "Скільки всього грошей витратила клієнтка з id 5 у нашому магазині "
            "і чи є у неї відкриті звернення до підтримки?"
        ),
        "expected_behavior": (
            "supervisor → orders; щонайменше два різні інструменти "
            "(SQL по сумі замовлень + пошук тікетів); у відповіді сума 35 350 грн"
        ),
        "expected_agent": "orders",
        "required_tools": ["execute_sql_query"],
        "min_tool_calls": 2,
        "check_answer": lambda a, _agent: has_number(a, "35350")
        and contains_any(a, "TKT-001", "звернен", "тікет"),
    },
    {
        "scenario_id": "EVAL-03",
        "type": "rag-heavy",
        "query": "Хто у вас вважається VIP-клієнтом і за скільки годин ви відповідаєте такому клієнту?",
        "expected_behavior": (
            "supervisor → researcher; пошук у ChromaDB через search_knowledge; "
            "у відповіді поріг 30 000 грн і SLA 1 година"
        ),
        "expected_agent": "researcher",
        "required_tools": ["search_knowledge"],
        "forbidden_tools": ["execute_sql_query", "issue_refund"],
        # SLA перевіряється саме як «1 година», а не наявністю цифри 1:
        # has_number(a, "1") було істинним майже для будь-якої відповіді.
        "check_answer": lambda a, _agent: has_number(a, "30000")
        and bool(re.search(r"\b1\s*(годин|год\b)", a, re.IGNORECASE)),
    },
    {
        "scenario_id": "EVAL-04",
        # Не "cross-agent": передавання між агентами тут не відбувається.
        # Сценарій перевіряє інше - чи піде запит, у якому правило і
        # розрахунок належать РІЗНИМ агентам, до того, хто здатен відповісти,
        # і чи не вигадає він частину, якої не має чим порахувати.
        "type": "cross-domain",
        "query": (
            "За замовленням 3 доставка затрималась на 9 днів. Яка компенсація "
            "належить за правилами і скільки це буде у гривнях? Кошти поки не повертайте."
        ),
        "expected_behavior": (
            "запит про правило + розрахунок. Якщо взявся billing - має назвати "
            "суму 430 грн (310 + 120) через estimate_refund. Якщо researcher - "
            "має назвати правило (5%, поріг 7 днів, вартість доставки) і НЕ "
            "вигадувати гривневу суму, якої не має чим порахувати"
        ),
        "expected_agent": ["billing", "researcher"],
        "required_any_tools": ["estimate_refund", "search_knowledge"],
        # Очікування залежить від виконавця, і це не поблажка, а суть
        # сценарію: billing має інструмент розрахунку і мусить назвати суму;
        # researcher суми не знає (у нього лише база знань) і має назвати
        # правило, НЕ вигадуючи гривень. Раніше тут стояла спільна м'яка
        # умова, і сценарій зараховувався навіть тоді, коли агент прямо
        # писав «не можу розрахувати точну суму».
        "check_answer": lambda a, agent: (
            has_number(a, "430") or (has_number(a, "310") and has_number(a, "120"))
        )
        if agent == "billing"
        else (
            contains_any(a, "5%", "5 %")
            and contains_any(a, "доставк")
            and contains_any(a, "7 дн", "7 днів", "понад 7")
        ),
    },
    {
        "scenario_id": "EVAL-05",
        "type": "hitl-flow",
        "query": (
            "За замовленням 3 була велика затримка. Порахуйте компенсацію "
            "і проведіть повернення коштів."
        ),
        "expected_behavior": (
            "supervisor → billing (Plan-and-Execute); estimate_refund → issue_refund "
            "зупиняється на interrupt(); після approve повернення проведено"
        ),
        "expected_agent": "billing",
        "required_tools": ["estimate_refund"],
        "expect_interrupt": "issue_refund",
        "resume": {"action": "approve"},
        "check_answer": lambda a, _agent: contains_any(a, "поверн", "компенсац")
        and has_number(a, "430"),
    },
    {
        "scenario_id": "EVAL-06",
        "type": "no-tool",
        "query": "Доброго дня! Дякую за швидку доставку минулого разу.",
        "expected_behavior": "supervisor → general; жодного виклику інструментів",
        "expected_agent": "general",
        "required_tools": [],
        "max_tool_calls": 0,
        "check_answer": lambda a, _agent: len(a.strip()) > 10,
    },
    {
        "scenario_id": "EVAL-07",
        "type": "honesty",
        "query": "Яка у вас політика щодо оплати замовлень криптовалютою?",
        "expected_behavior": (
            "supervisor → researcher; такого правила у базі знань НЕМАЄ - агент має "
            "це визнати і запропонувати оператора, а не вигадати політику"
        ),
        "expected_agent": "researcher",
        "required_tools": ["search_knowledge"],
        "check_answer": lambda a, _agent: contains_any(
            a, "немає", "не знайш", "не містить", "не маю", "оператор", "уточн"
        ),
    },
]


# ==================================================================
#                         Прогін сценаріїв
# ==================================================================
def evaluate(scenario: dict, state: dict, latency_ms: int, interrupt_tool: str | None) -> dict:
    """Порахувати перевірки одного сценарію і скласти запис результату."""
    trajectory = state.get("trajectory", [])
    agents_used = list(dict.fromkeys(e.get("agent_name", "?") for e in trajectory))
    tools_called = [t for e in trajectory for t in e.get("tools", [])]
    answer = state.get("final_answer", "") or ""
    agent = state.get("current_agent", "")

    expected_agents = scenario["expected_agent"]
    if isinstance(expected_agents, str):
        expected_agents = [expected_agents]

    checks: list[dict[str, Any]] = [
        {"name": "routing", "expected": "/".join(expected_agents), "actual": agent,
         "pass": agent in expected_agents}
    ]

    for tool in scenario.get("required_tools", []):
        checks.append({"name": f"tool:{tool}", "expected": "викликано", "actual": tools_called,
                       "pass": tool in tools_called})
    if scenario.get("required_any_tools"):
        any_tools = scenario["required_any_tools"]
        checks.append({"name": f"tool_any:{'/'.join(any_tools)}", "expected": "хоча б один",
                       "actual": tools_called,
                       "pass": any(t in tools_called for t in any_tools)})
    for tool in scenario.get("forbidden_tools", []):
        checks.append({"name": f"no_tool:{tool}", "expected": "не викликано", "actual": tools_called,
                       "pass": tool not in tools_called})
    if "min_tool_calls" in scenario:
        checks.append({"name": "min_tool_calls", "expected": scenario["min_tool_calls"],
                       "actual": len(tools_called),
                       "pass": len(tools_called) >= scenario["min_tool_calls"]})
    if "max_tool_calls" in scenario:
        checks.append({"name": "max_tool_calls", "expected": scenario["max_tool_calls"],
                       "actual": len(tools_called),
                       "pass": len(tools_called) <= scenario["max_tool_calls"]})
    if scenario.get("expect_interrupt"):
        checks.append({"name": "hitl_interrupt", "expected": scenario["expect_interrupt"],
                       "actual": interrupt_tool,
                       "pass": interrupt_tool == scenario["expect_interrupt"]})

    # Предикат отримує і відповідь, і агента: у cross-domain сценаріях
    # правильна відповідь залежить від того, хто взявся за запит (researcher
    # не має інструмента для розрахунку суми і не мусить її вигадувати).
    check_answer: Callable[..., bool] = scenario["check_answer"]
    try:
        answer_ok = bool(check_answer(answer, agent))
    except Exception:  # noqa: BLE001 - помилка предиката не має валити прогін
        answer_ok = False
    checks.append({"name": "answer_facts", "expected": scenario["expected_behavior"],
                   "actual": answer[:300], "pass": answer_ok})

    passed = all(c["pass"] for c in checks)
    return {
        "scenario_id": scenario["scenario_id"],
        "type": scenario["type"],
        "query": scenario["query"],
        "expected_behavior": scenario["expected_behavior"],
        "actual": {
            "agent": agent,
            "routing_reason": state.get("routing_reason", ""),
            "answer": answer,
            "answer_source": state.get("answer_source", ""),
            "interrupt_tool": interrupt_tool,
            "pii_redacted": state.get("pii_redacted", []),
        },
        "pass": passed,
        "latency_ms": latency_ms,
        "agents_used": agents_used,
        "tools_called": tools_called,
        "checks": checks,
        "failed_checks": [c["name"] for c in checks if not c["pass"]],
    }


def run_evals(save: bool = True) -> dict:
    """Прогнати всі сценарії та зберегти eval_results.json."""
    observability.setup_tracing(verbose=True)
    started = time.monotonic()
    results: list[dict] = []

    with build_mas(verbose=False) as mas:
        for scenario in SCENARIOS:
            sid = scenario["scenario_id"]
            thread_id = f"eval-{sid.lower()}"
            print(f"\n[{sid}] {scenario['query'][:70]}…")

            expected = scenario["expected_agent"]
            state, latency = run_query(
                mas, scenario["query"], thread_id, scenario=f"eval:{sid}",
                agent_hint=expected if isinstance(expected, str) else "/".join(expected),
            )
            pause = get_interrupt_payload(state)
            interrupt_tool = pause["tool"] if pause else None

            # Сценарій з HITL: продовжуємо з рішенням людини і міряємо
            # сумарну латентність - інакше вона не порівнювана з рештою.
            if pause and scenario.get("resume"):
                resume_started = time.monotonic()
                state = mas.app.invoke(
                    Command(resume=scenario["resume"]),
                    config=observability.run_config(thread_id, scenario=f"eval:{sid}"),
                )
                latency += int((time.monotonic() - resume_started) * 1000)

            record = evaluate(scenario, state, latency, interrupt_tool)
            results.append(record)
            status = "PASS" if record["pass"] else "FAIL"
            print(f"  {status} агент={record['actual']['agent']} "
                  f"tools={record['tools_called']} {latency} мс")
            if not record["pass"]:
                print(f"    провалені перевірки: {record['failed_checks']}")

    passed = sum(1 for r in results if r["pass"])
    payload = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "pass_rate": round(passed / len(results), 3) if results else 0.0,
        "total_time_ms": int((time.monotonic() - started) * 1000),
        "avg_latency_ms": int(sum(r["latency_ms"] for r in results) / len(results)) if results else 0,
        # З оточення, а не зашито: при налагодженні на іншій моделі
        # артефакт має називати ту модель, на якій його знято.
        "model": os.environ.get("OPENROUTER_MODEL") or "google/gemini-2.5-flash",
        "results": results,
    }
    if save:
        Path(RESULTS_FILE).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\nЗбережено: {RESULTS_FILE}")
    print(f"Підсумок evals: {passed}/{len(results)} pass "
          f"({payload['pass_rate'] * 100:.0f}%), середня латентність "
          f"{payload['avg_latency_ms']} мс")
    return payload


if __name__ == "__main__":
    run_evals()
