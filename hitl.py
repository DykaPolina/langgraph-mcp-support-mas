"""
Human-in-the-Loop: пауза на підтвердження ризикової MCP-дії (Завдання 4).

Ризикова дія у ДЗ3 - `issue_refund` на MCP-сервері: вона списує кошти на
користь клієнта, тобто незворотна і коштує компанії грошей. Перед її
виконанням граф зупиняється через `interrupt()` і чекає рішення оператора:
approve / reject / edit.

Три відмінності від HITL у ДЗ2 (де підтверджувався локальний
`apply_data_change`):

1. **Ризик визначається метаданими сервера, а не списком назв в агенті.**
   `RISKY_MCP_TOOLS` збирається з `destructiveHint` анотацій MCP-інструментів
   (див. `risky_tools_from_annotations`). Якщо на сервері зʼявиться новий
   руйнівний інструмент, він одразу потрапить під HITL - без правок в агенті.
   Зашитий список назв дав би зворотне: новий інструмент проїхав би повз.

2. **Дія виконується не в памʼяті процесу агента, а на іншому боці
   протоколу.** Тому після approve вузол викликає інструмент через
   MCP-міст, а не через локальний `run_tool`.

3. **Підтвердження - не єдиний рівень.** Сервер незалежно перевіряє ліміт
   ескалації (5 000 грн) та ідемпотентність. Навіть якщо оператор помилково
   підтвердить повернення на 9 000 грн, воно не пройде. HITL захищає від
   помилки агента, серверні перевірки - від помилки людини.

Чому підтвердження живе в ОКРЕМОМУ вузлі, а не всередині executor (той
самий висновок, що й у ДЗ2): після `Command(resume=...)` LangGraph
перезапускає вузол, у якому стався `interrupt()`, З ПОЧАТКУ. Якби пауза
стояла всередині executor-вузла, повторно виконався б і виклик LLM - модель
могла б згенерувати ІНШІ аргументи, і виконалося б не те, що бачила людина.
Тому executor лише готує виклик у `state['pending_call']` (стан фіксує
чекпоінтер), а `approval_gate` не робить нічого, крім паузи та виконання
рівно тих аргументів, які були показані оператору.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from langchain_core.messages import AIMessage
from langgraph.types import interrupt

from trajectory_logger import log_step

# Запасний перелік на випадок, якщо метадані сервера недоступні
# (fail-safe: краще зайва пауза, ніж пропущене списання коштів).
RISKY_MCP_TOOLS: frozenset[str] = frozenset({"issue_refund"})


def risky_tools_from_annotations(annotations: dict[str, dict]) -> frozenset[str]:
    """Визначити ризикові інструменти за метаданими MCP-сервера.

    Args:
        annotations: {назва: {"read_only": bool, "destructive": bool, ...}} -
            те, що повертає `SupportMCP.tool_annotations()`.

    Returns:
        Множина назв інструментів, які потребують підтвердження людини:
        позначені `destructiveHint` або не позначені `readOnlyHint`.
    """
    risky = {
        name
        for name, meta in (annotations or {}).items()
        if meta.get("destructive") or not meta.get("read_only")
    }
    return frozenset(risky or RISKY_MCP_TOOLS)


def build_approval_request(pending: dict, state: dict) -> dict:
    """Скласти payload, який побачить оператор під час паузи.

    Повертається звичайний dict: він серіалізується чекпоінтером і віддається
    клієнту у полі `__interrupt__`, тож із ним однаково працюють і консольна
    демонстрація, і будь-який UI.
    """
    args = pending.get("args", {})
    risk = (
        "Незворотна фінансова операція: кошти списуються з рахунку компанії "
        "на користь клієнта. Перевірте суму та підставу."
    )
    return {
        "type": "approval_request",
        "tool": pending.get("name", "?"),
        "args": args,
        "agent_name": state.get("current_agent", ""),
        "step_index": pending.get("step_index"),
        "step_text": pending.get("step_text", ""),
        "task": state.get("task", ""),
        "justification": pending.get("justification", ""),
        "risk": risk,
        "message": (
            "⚠️  ПОТРІБНЕ ПІДТВЕРДЖЕННЯ РИЗИКОВОЇ ДІЇ\n"
            f"Агент: {state.get('current_agent', '?')}\n"
            f"Крок плану: {pending.get('step_text', '')}\n"
            f"Інструмент (MCP): {pending.get('name', '?')}\n"
            f"Аргументи: {json.dumps(args, ensure_ascii=False)}\n"
            f"Ризик: {risk}\n"
            "Обґрунтування агента (за шаблоном refund_justification з MCP-сервера):\n"
            f"{pending.get('justification', '(не надано)')}\n"
            "Рішення: {'action': 'approve'} | {'action': 'reject', 'reason': ...} | "
            "{'action': 'edit', 'args': {...}}"
        ),
    }


def normalize_decision(decision: Any) -> dict:
    """Привести рішення людини до вигляду {action, args, reason}.

    Рішення може прийти як dict, bool або рядок - вузол не має падати через
    формат. Усе, що не розпізналось як явне підтвердження, трактується як
    ВІДМОВА (fail-safe: за замовчуванням ризикова дія НЕ виконується).
    """
    if isinstance(decision, dict):
        action = str(decision.get("action", "")).strip().lower()
        if not action:
            action = "approve" if decision.get("approved") else "reject"
        if action == "edit" and not decision.get("args"):
            action = "approve"       # правки не передали - це звичайне approve
        if action not in {"approve", "reject", "edit"}:
            action = "reject"
        return {
            "action": action,
            "args": decision.get("args") or {},
            "reason": str(decision.get("reason", "")),
        }
    if isinstance(decision, bool):
        return {"action": "approve" if decision else "reject", "args": {}, "reason": ""}
    if isinstance(decision, str):
        approved = decision.strip().lower() in {"approve", "approved", "yes", "y", "так"}
        return {
            "action": "approve" if approved else "reject",
            "args": {},
            "reason": "" if approved else decision,
        }
    return {
        "action": "reject",
        "args": {},
        "reason": f"нерозпізнаний формат рішення: {type(decision).__name__}",
    }


def make_approval_node(
    call_tool: Callable[[str, dict], str],
    log: Callable[[str, str], None],
) -> Callable[[dict], dict]:
    """Створити вузол `approval_gate`.

    Args:
        call_tool: як виконати підтверджений інструмент - `SupportMCP.call_tool`.
            Передається аргументом, а не імпортується, щоб цей модуль не тягнув
            за собою MCP-міст (і щоб у тестах можна було підставити заглушку).
        log: функція друку прогресу вузлів графа.

    Returns:
        Функцію-вузол LangGraph.
    """

    def approval_gate(state: dict) -> dict:
        pending = state.get("pending_call")
        if not pending:
            # Захисна гілка: сюди маршрутизує лише executor і лише з
            # підготовленим викликом.
            return {"pending_call": None, "pending_approval": False}

        step_idx = pending.get("step_index", state.get("current_step", 0))
        request = build_approval_request(pending, state)
        log("approval", f"⏸  interrupt: чекаю рішення людини щодо '{pending['name']}'")

        # -- ТУТ ГРАФ ЗУПИНЯЄТЬСЯ --------------------------------------
        # interrupt() зберігає стан у чекпоінтері та повертає керування
        # клієнту. Після app.invoke(Command(resume=...)) вузол виконається
        # спочатку, але цей виклик одразу поверне рішення людини.
        decision = normalize_decision(interrupt(request))
        action = decision["action"]

        if action == "reject":
            reason = decision["reason"] or "без пояснення"
            result = (
                f"⛔ ВІДХИЛЕНО оператором. Причина: {reason}. "
                f"Інструмент '{pending['name']}' НЕ виконувався, кошти не рухались."
            )
            final_args = pending["args"]
            status = "rejected"
            log("approval", f"⛔ reject: {reason}")
        else:
            # edit = approve зі зміненими аргументами: беремо оригінальні
            # аргументи агента і накладаємо поверх правки людини.
            final_args = {**pending["args"], **decision["args"]}
            tool_output = call_tool(pending["name"], final_args)
            # Сервер міг відмовити навіть підтвердженій дії (ліміт, дубль) -
            # це другий, незалежний від людини рівень захисту.
            failed = '"status": "error"' in tool_output or "Помилка" in tool_output
            status = "error" if failed else "ok"
            prefix = "✏️ ВІДРЕДАГОВАНО ТА ПІДТВЕРДЖЕНО" if action == "edit" else "✅ ПІДТВЕРДЖЕНО"
            result = f"{prefix} оператором. Результат: {tool_output}"
            log("approval", f"{prefix.lower()}: {tool_output[:160]}")

        step_no = step_idx + 1
        return {
            "current_step": step_idx + 1,
            "results": [*state.get("results", []), f"Крок {step_no}: {result}"],
            "pending_call": None,
            "pending_approval": False,
            "messages": [AIMessage(content=f"Крок {step_no}: {result}")],
            "tool_log": [
                *state.get("tool_log", []),
                {
                    "step": step_no,
                    "agent": state.get("current_agent", "billing"),
                    "tool": pending["name"],
                    "args": final_args,
                    "status": status,          # що вийшло: ok / error / rejected
                    "origin": "llm",           # виклик запропонувала модель
                    "decision": action,        # що вирішила людина
                    "human_reason": decision["reason"],
                },
            ],
            "trajectory": [
                log_step(
                    agent_name="human",
                    node="approval_gate",
                    action=f"{pending['name']}({json.dumps(final_args, ensure_ascii=False)})",
                    output=result,
                    tools=[pending["name"]] if action != "reject" else [],
                    run_id=state.get("session_id", ""),
                    extra={"decision": action, "reason": decision["reason"], "status": status},
                )
            ],
        }

    return approval_gate


# -- Самоперевірка без графа і без LLM -----------------------------
def _self_test() -> None:
    assert normalize_decision({"action": "approve"})["action"] == "approve"
    assert normalize_decision({"approved": True})["action"] == "approve"
    assert normalize_decision(True)["action"] == "approve"
    assert normalize_decision("approve")["action"] == "approve"
    assert normalize_decision("так")["action"] == "approve"
    # Fail-safe: усе незрозуміле - відмова.
    assert normalize_decision(None)["action"] == "reject"
    assert normalize_decision(42)["action"] == "reject"
    assert normalize_decision({"action": "щось"})["action"] == "reject"
    # edit без аргументів - це просто approve, а не мовчазна відмова.
    assert normalize_decision({"action": "edit"})["action"] == "approve"
    edited = normalize_decision({"action": "edit", "args": {"amount_uah": 800.0}})
    assert edited["action"] == "edit" and edited["args"]["amount_uah"] == 800.0

    # Ризик визначається метаданими сервера.
    annotations = {
        "get_order_status": {"read_only": True, "destructive": False},
        "estimate_refund": {"read_only": True, "destructive": False},
        "issue_refund": {"read_only": False, "destructive": True},
    }
    assert risky_tools_from_annotations(annotations) == frozenset({"issue_refund"})
    assert risky_tools_from_annotations({}) == RISKY_MCP_TOOLS      # fail-safe

    request = build_approval_request(
        {"name": "issue_refund", "args": {"order_id": 7, "amount_uah": 1600.0},
         "step_text": "провести компенсацію",
         "justification": "затримка доставки 9 днів, промокод 5% за kb_delivery_compensation"},
        {"current_agent": "billing", "task": "клієнт просить компенсацію"},
    )
    assert request["tool"] == "issue_refund"
    assert "1600" in request["message"] and "billing" in request["message"]
    # Оператор має бачити не лише аргументи, а й підставу та опис ризику -
    # інакше рядок матриці ASI09 про «дію очима агента» неправдивий.
    assert "затримка доставки 9 днів" in request["message"]
    assert "Незворотна фінансова операція" in request["message"]
    print("Самоперевірка HITL пройдена (normalize_decision, метадані ризику, payload).")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        # Три сценарії approve / reject / edit на живому графі.
        from demos import run_hitl_scenarios

        run_hitl_scenarios()
    else:
        _self_test()
