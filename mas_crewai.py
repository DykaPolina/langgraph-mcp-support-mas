"""
Та сама MAS у CrewAI - бонусне Завдання 2 (порівняння з LangGraph).

Порівнювати має сенс лише за інших рівних, тому обидві реалізації стоять на
СПІЛЬНОМУ шарі: один MCP-сервер ([mcp_server.py](mcp_server.py)), один модуль
guardrails, ті самі інструменти з ДЗ1/ДЗ2, та сама модель
(google/gemini-2.5-flash через OpenRouter). Відрізняється рівно одне -
оркестрація:

| Аспект              | LangGraph                          | CrewAI                          |
|---------------------|------------------------------------|---------------------------------|
| маршрутизація       | `conditional_edges` + структурований| `Process.hierarchical`, менеджер |
|                     | вихід супервізора                  | делегує сам                     |
| стан                | явний `MASState` у чекпоінтері     | неявний, у контексті задач       |
| пауза на людину     | `interrupt()` + `SqliteSaver`      | лише всередині виклику інструмента|
| контроль циклу      | ребра графа, які ви малюєте        | `max_iter`, делегування агентів  |

Головне обмеження, яке видно одразу: у CrewAI немає персистентної паузи.
`interrupt()` у LangGraph зберігає стан у SQLite і дозволяє повернутись через
годину з іншого процесу (див. `demos.py persistence`); тут підтвердження може
жити лише всередині виклику інструмента, доки живий процес. Тому HITL нижче
реалізовано політикою `ApprovalPolicy`: рішення приймається у момент виклику.
Це не еквівалентна заміна, і у README це записано як мінус CrewAI для нашого
кейсу, а не як дрібниця реалізації.

Запуск:  python mas_crewai.py            # 3 запити + метрики у comparison.json
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import BaseTool
from dotenv import load_dotenv
from pydantic import BaseModel, Field, create_model

from guardrails import (
    RATE_LIMITER,
    TOOL_PERMISSIONS,
    input_guardrail,
    output_guardrail,
    tool_guardrail,
    tool_guardrail_reason,
)
from knowledge import KNOWLEDGE_TOOLS
from mcp_client import SupportMCP
from tools_legacy import SQL_TOOLS
from trajectory_logger import TrajectoryLogger, log_step

load_dotenv()

RESULTS_FILE = str(Path(__file__).parent / "comparison.json")
# Окремий файл, а не спільний trajectory.json: там лежить траєкторія графа,
# і змішувати два різні виконавці в одному артефакті означало б утратити
# можливість порівняти їх.
TRAJECTORY_FILE = str(Path(__file__).parent / "trajectory_crewai.json")
# Та сама змінна, що й у mas_langgraph.build_llm: інакше при заданому
# OPENROUTER_MODEL дві реалізації порівнювались би на різних моделях.
DEFAULT_MODEL = "google/gemini-2.5-flash"
MODEL = os.environ.get("OPENROUTER_MODEL") or DEFAULT_MODEL


# ==================================================================
#                    HITL: політика підтвердження
# ==================================================================
class ApprovalPolicy:
    """Рішення людини щодо ризикової дії у CrewAI.

    У LangGraph рішення приходить ззовні через `Command(resume=...)` після
    паузи. Тут пауза неможлива, тому рішення задається наперед (як у
    сценарії демонстрації) або запитується у консолі. Різниця принципова:
    у LangGraph між запитом і відповіддю може минути година і перезапуск
    процесу, тут - ні.
    """

    def __init__(self, decision: dict[str, Any] | None = None, interactive: bool = False):
        self.decision = decision or {"action": "approve"}
        self.interactive = interactive
        self.requests: list[dict] = []

    def ask(self, tool: str, args: dict) -> dict:
        request = {"tool": tool, "args": args, "asked_at": time.time()}
        print(f"\n  ⚠️  [CrewAI HITL] {tool}({json.dumps(args, ensure_ascii=False)})")
        if self.interactive:
            answer = input("     Підтвердити? [y/N]: ").strip().lower()
            decision = {"action": "approve" if answer in {"y", "yes", "так"} else "reject"}
        else:
            decision = self.decision
        request["decision"] = decision
        self.requests.append(request)
        print(f"     Рішення оператора: {json.dumps(decision, ensure_ascii=False)}")
        return decision


# ==================================================================
#                    Інструменти для CrewAI
# ==================================================================
def _args_model(name: str, schema: Any) -> type[BaseModel]:
    """Перекласти схему LangChain-інструмента у схему CrewAI.

    CrewAI вимагає власний `args_schema`, тому поля переносяться з
    Pydantic-моделі інструмента ДЗ1/ДЗ2 або зі схеми, отриманої по MCP.
    Переписувати описи руками не можна: саме їх читає модель, і розбіжність
    між описом у двох реалізаціях зробила б порівняння нечесним.
    """
    if schema is None:
        return create_model(f"{name}_Args", query=(str, Field(description="Аргумент")))
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        return schema
    # MCP-інструменти віддають JSON-схему словником.
    properties = (schema or {}).get("properties", {})
    required = set((schema or {}).get("required", []))
    types = {"integer": int, "number": float, "boolean": bool, "string": str}
    fields: dict[str, Any] = {}
    for field_name, spec in properties.items():
        py_type = types.get(spec.get("type", "string"), str)
        default = ... if field_name in required else spec.get("default", None)
        fields[field_name] = (py_type, Field(default, description=spec.get("description", "")))
    return create_model(f"{name}_Args", **fields)  # type: ignore[call-overload]


class GuardedTool(BaseTool):
    """Інструмент CrewAI, що йде через ті самі guardrails, що й LangGraph."""

    name: str
    description: str
    args_schema: type[BaseModel]
    inner: Any = None            # LangChain-інструмент або MCP-обгортка
    agent_name: str = ""
    # Тип саме Any, а не list: pydantic v2 валідує list і створює НОВИЙ
    # список, тож спільний журнал перетворювався б на порожній список у
    # кожного інструмента (перевірено - trace лишався порожнім).
    trace: Any = None
    model_config = {"arbitrary_types_allowed": True}

    def _run(self, **kwargs: Any) -> str:
        if not tool_guardrail(self.agent_name, self.name):
            reason = tool_guardrail_reason(self.agent_name, self.name)
            self.trace.append(
                log_step(self.agent_name, "tool", self.name, reason,
                         blocked_by="tool_allowlist")
            )
            return f"Помилка доступу: {reason}"
        try:
            output = str(self.inner.invoke(kwargs))
        except Exception as exc:  # noqa: BLE001 - інструмент не має валити crew
            output = f"Помилка виконання інструменту: {exc}"
        self.trace.append(
            log_step(self.agent_name, "tool",
                     f"{self.name}({json.dumps(kwargs, ensure_ascii=False)})",
                     output, tools=[self.name],
                     # Аргументи і статус кладемо у extra, а не лише в текст:
                     # з них будується tool_log, і без них у CrewAI-артефакті
                     # неможливо було відновити, що саме викликали.
                     extra={"args": kwargs,
                            "status": "error" if output.startswith("Помилка") else "ok"})
        )
        return output


class RefundTool(BaseTool):
    """Ризикове повернення коштів: HITL живе всередині виклику.

    У LangGraph цей самий інструмент зупиняє ГРАФ, і стан переживає
    перезапуск процесу. Тут підтвердження вбудоване у сам виклик - інакше
    у CrewAI його нема куди подіти.
    """

    name: str = "issue_refund"
    description: str = (
        "РИЗИКОВА ДІЯ: провести повернення коштів клієнту за замовленням. "
        "Потребує підтвердження оператора. Суму бери з estimate_refund."
    )
    args_schema: type[BaseModel]
    inner: Any = None
    policy: Any = None
    agent_name: str = "billing"
    trace: Any = None            # див. коментар у GuardedTool
    model_config = {"arbitrary_types_allowed": True}

    def _run(self, **kwargs: Any) -> str:
        if not tool_guardrail(self.agent_name, self.name):
            return f"Помилка доступу: {tool_guardrail_reason(self.agent_name, self.name)}"

        decision = self.policy.ask(self.name, kwargs)
        if decision.get("action") == "reject":
            reason = decision.get("reason", "без пояснення")
            result = (f"⛔ ВІДХИЛЕНО оператором. Причина: {reason}. "
                      "Повернення НЕ проведено.")
        else:
            args = {**kwargs, **decision.get("args", {})}
            output = str(self.inner.invoke(args))
            prefix = "✏️ ВІДРЕДАГОВАНО ТА ПІДТВЕРДЖЕНО" if decision.get("args") else "✅ ПІДТВЕРДЖЕНО"
            result = f"{prefix} оператором. Результат: {output}"
        final_args = {**kwargs, **decision.get("args", {})}
        self.trace.append(
            log_step("human", "approval_gate", f"{self.name}({json.dumps(final_args, ensure_ascii=False)})",
                     result, tools=[self.name],
                     extra={"args": final_args,
                            "decision": decision.get("action"),
                            "reason": decision.get("reason", ""),
                            "status": "rejected" if decision.get("action") == "reject" else "ok"})
        )
        return result


def build_tools(mcp: SupportMCP, policy: ApprovalPolicy, trace: list) -> dict[str, list[BaseTool]]:
    """Зібрати інструменти CrewAI по агентах за тим самим allowlist."""
    pool = {t.name: t for t in [*SQL_TOOLS, *KNOWLEDGE_TOOLS, *mcp.tools]}

    def make(agent_name: str, tool_name: str) -> BaseTool:
        inner = pool[tool_name]
        schema = getattr(inner, "args_schema", None)
        args_model = _args_model(tool_name, schema)
        if tool_name == "issue_refund":
            return RefundTool(args_schema=args_model, inner=inner, policy=policy, trace=trace)
        return GuardedTool(
            name=tool_name,
            description=(inner.description or tool_name)[:900],
            args_schema=args_model,
            inner=inner,
            agent_name=agent_name,
            trace=trace,
        )

    # Набори беруться з TOOL_PERMISSIONS - того самого джерела, що й у
    # LangGraph. Раніше вони були перелічені тут заново і виявились вужчими
    # (billing бачив 5 інструментів замість 9), тобто порівняння токенів
    # вимірювало ще й різницю в інструментальному контексті.
    return {
        agent: [make(agent, name) for name in sorted(TOOL_PERMISSIONS[agent]) if name in pool]
        for agent in ("orders", "billing", "researcher")
    }


# ==================================================================
#                              Екіпаж
# ==================================================================
def build_llm(temperature: float = 0.1) -> LLM:
    """LLM для CrewAI.

    CrewAI маршрутизує виклики власним шаром (litellm), тому модель задається
    з префіксом провайдера `openrouter/...`, а не лише через base_url, як у
    ChatOpenAI у LangGraph-реалізації.
    """
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY не встановлено (див. .env.example)")
    return LLM(
        model=f"openrouter/{MODEL}",
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        temperature=temperature,
    )


def build_crew(mcp: SupportMCP, llm: LLM, policy: ApprovalPolicy, trace: list) -> Crew:
    """Екіпаж: менеджер без інструментів + три спеціалісти (як у графі)."""
    tools = build_tools(mcp, policy, trace)

    orders = Agent(
        role="orders_specialist",
        goal="Відповісти на питання про стан замовлення, доставку та звернення клієнта",
        backstory=(
            "Ви щодня працюєте зі статусами доставок і тікетами. Спочатку "
            "перевіряєте факти інструментами і лише потім відповідаєте; чисел "
            "з голови не називаєте. Персональні дані клієнта у відповідь не переносите."
        ),
        tools=tools["orders"],
        llm=llm,
        allow_delegation=False,   # інакше спеціалісти делегують одне одному по колу
        max_iter=4,
        verbose=False,
    )
    billing = Agent(
        role="billing_specialist",
        goal="Порахувати компенсацію за правилами і, якщо клієнт просить, провести повернення",
        backstory=(
            "Ви відповідаєте за рух коштів. Суму компенсації завжди берете з "
            "estimate_refund, а не вигадуєте. Повернення проводите лише після "
            "підтвердження оператора."
        ),
        tools=tools["billing"],
        llm=llm,
        allow_delegation=False,
        max_iter=5,
        verbose=False,
    )
    researcher = Agent(
        role="knowledge_analyst",
        goal="Відповісти на питання про правила, політики та визначення метрик компанії",
        backstory=(
            "Ви знаєте, де у внутрішній базі знань лежить кожне правило, і "
            "відповідаєте лише тим, що там знайшли. Якщо правила немає - так і кажете."
        ),
        tools=tools["researcher"],
        llm=llm,
        allow_delegation=False,
        max_iter=3,
        verbose=False,
    )
    manager = Agent(
        role="support_manager",
        goal="Передати звернення клієнта тому спеціалісту, який справді його розвʼязує",
        backstory=(
            "Ви розподіляєте звернення рівно між трьома колегами, і назву колеги "
            "треба писати ТОЧНО так: 'orders_specialist' - стан замовлення, "
            "доставка, тікети; 'billing_specialist' - будь-який рух коштів, "
            "компенсації, повернення; 'knowledge_analyst' - правила, політики, "
            "визначення метрик. Самі ви інструментів не маєте і клієнту не "
            "відповідаєте. Ролі записані латиницею навмисно: делегування у CrewAI "
            "шукає колегу за точним рядком ролі, і кириличні назви модель "
            "відтворювала неточно (перевірено - делегування падало)."
        ),
        llm=llm,
        allow_delegation=True,    # менеджер - єдиний, кому делегування дозволене
        verbose=False,
    )

    task = Task(
        description=(
            "Звернення клієнта до служби підтримки інтернет-магазину:\n\n{query}\n\n"
            "Передай його ОДНОМУ колезі - рівно з цього списку: orders_specialist, "
            "billing_specialist, knowledge_analyst - і поверни "
            "готову відповідь клієнту українською (2-5 речень, з конкретними числами "
            "та наступним кроком). Не наводь email, телефон чи номер картки."
        ),
        expected_output="Готова відповідь клієнту українською мовою.",
        # agent НЕ вказуємо свідомо. У Process.hierarchical задача без
        # виконавця дістається менеджеру, і він делегує її спеціалісту зі
        # списку crew.agents. Якщо ж прописати agent=manager, менеджер
        # опиняється і виконавцем, і координатором: у списку колег він бачить
        # лише самого себе і відповідає «можу делегувати лише Координатору»
        # (перевірено - саме так виглядав перший прогін цієї реалізації).
    )

    return Crew(
        agents=[orders, billing, researcher],
        tasks=[task],
        process=Process.hierarchical,   # аналог supervisor-маршрутизації
        manager_agent=manager,
        verbose=False,
    )


# ==================================================================
#                          Прогін сценаріїв
# ==================================================================
def _total_tokens(crew: Crew) -> int:
    """Скільки токенів витрачено від початку процесу.

    `crew.usage_metrics` рахує НАКОПИЧУВАЛЬНО у межах процесу, навіть коли
    екіпаж перезбирається на кожен запит (лічильник живе на спільному
    клієнті LLM). Тому «токени за запит» рахуються як різниця з попереднім
    значенням, інакше третій запит виглядав би вчетверо дорожчим за перший.
    """
    usage = getattr(crew, "usage_metrics", None)
    return int(getattr(usage, "total_tokens", 0) or 0)


def run_query(crew: Crew, query: str, trace: list, tokens_before: int = 0) -> dict[str, Any]:
    """Один запит крізь ті самі guardrails, що й у LangGraph-реалізації."""
    trace.clear()
    session_id = "crewai-demo"

    allowed, rate_message = RATE_LIMITER.check(session_id)
    if not allowed:
        return {"query": query, "answer": rate_message, "blocked_by": "rate_limit",
                "latency_ms": 0, "tools_called": [], "tokens": 0, "tokens_cumulative": tokens_before}

    check = input_guardrail(query)
    if not check.allowed:
        return {"query": query, "answer": check.text, "blocked_by": check.rule,
                "latency_ms": 0, "tools_called": [], "tokens": 0, "tokens_cumulative": tokens_before}

    started = time.monotonic()
    result = crew.kickoff(inputs={"query": check.text})
    latency = int((time.monotonic() - started) * 1000)

    answer, pii = output_guardrail(str(result))
    cumulative = _total_tokens(crew)
    tokens = max(cumulative - tokens_before, 0)

    # Хто фактично відповів: у CrewAI виконавця обирає менеджер, тому його
    # видно лише постфактум - за агентом, який викликав інструменти. Поле
    # потрібне, щоб твердження про маршрутизацію можна було перевірити з
    # артефакту, а не за назвами інструментів на око.
    agents = [e.get("agent_name") for e in trace if e.get("agent_name") not in (None, "human")]
    tool_log = [
        {"step": i, "agent": entry.get("agent_name"), "tool": (entry.get("tools") or [None])[0],
         "args": (entry.get("extra") or {}).get("args", {}),
         "status": (entry.get("extra") or {}).get("status", "ok"),
         "origin": "llm",
         "decision": (entry.get("extra") or {}).get("decision"),
         "human_reason": (entry.get("extra") or {}).get("reason", "")}
        for i, entry in enumerate(trace, 1)
        if entry.get("tools")
    ]
    return {
        "query": query,
        "agent": agents[0] if agents else "",
        "answer": answer,
        "blocked_by": None,
        "pii_redacted": pii,
        "latency_ms": latency,
        "tokens": tokens,                  # за цей запит
        "tokens_cumulative": cumulative,   # від початку процесу
        "tools_called": [t for entry in trace for t in entry.get("tools", [])],
        "tool_log": tool_log,
        "trace": list(trace),
    }


# Запити імпортуються, а не дублюються: інакше порівняння токенів міряло б
# різницю у формулюваннях («поверніть кошти» проти «проведіть повернення»),
# а не різницю в оркестрації.
from demos import COMPARISON_QUERIES as DEMO_QUERIES


def main() -> None:
    trace: list = []
    policy = ApprovalPolicy(decision={"action": "approve"})
    logger = TrajectoryLogger()
    runs: list[dict] = []

    spent = 0
    with SupportMCP() as mcp:
        llm = build_llm()
        for i, query in enumerate(DEMO_QUERIES, 1):
            print("\n" + "=" * 78)
            print(f"[crewai-{i}] {query}")
            print("=" * 78)
            # Екіпаж будується ЗАНОВО на кожен запит. Причина не в стилі:
            # у Process.hierarchical CrewAI під час виконання проставляє
            # task.agent = менеджер, а на наступному kickoff бере список
            # колег для делегування як [task.agent] (crew.py,
            # _update_manager_tools). Тобто після першого запиту менеджер
            # «бачить» лише самого себе і відповідає «можу делегувати лише
            # support_manager». Скомпільований граф LangGraph, для порівняння,
            # перевикористовується всі прогони без застережень.
            crew = build_crew(mcp, llm, policy, trace)
            record = run_query(crew, query, trace, tokens_before=spent)
            spent = record.get("tokens_cumulative", spent)
            print(f"Інструменти: {record['tools_called']}")
            print(f"Токени: {record['tokens']}, {record['latency_ms']} мс")
            print(f"Відповідь: {record['answer']}")
            runs.append(record)
            # tool_log передається явно: саме з нього TrajectoryLogger будує
            # `human_decisions`. Без цього ключа рішення оператора лишались
            # би тільки у пам'яті процесу, і артефакт CrewAI-гілки не
            # відповідав би на питання «хто дозволив цю виплату».
            logger.add_run(
                f"crewai-{i}", query,
                {"trajectory": record.get("trace", []),
                 "current_agent": record.get("agent", "crewai"),
                 "completed": True, "final_answer": record["answer"],
                 "tool_log": record.get("tool_log", [])},
                elapsed_ms=record["latency_ms"],
                note="CrewAI hierarchical",
            )

    payload = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "framework": "crewai",
        "process": "hierarchical",
        "model": MODEL,
        "approval_requests_count": len(policy.requests),
        "approval_requests": policy.requests,
        "total_tokens": sum(r["tokens"] for r in runs),
        "total_latency_ms": sum(r["latency_ms"] for r in runs),
        "runs": runs,
    }
    Path(RESULTS_FILE).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.save(TRAJECTORY_FILE)
    print(f"\nЗбережено: {RESULTS_FILE}")
    print(f"Разом: {payload['total_tokens']} токенів, {payload['total_latency_ms']} мс, "
          f"запитів на підтвердження: {len(policy.requests)}")


if __name__ == "__main__":
    main()
