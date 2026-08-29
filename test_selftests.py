"""
Збірка безмодельних перевірок в один pytest-прогін (гейт для CI).

Навіщо окремий файл. Самоперевірки `guardrails.py`, `hitl.py`,
`trajectory_logger.py` і оцінка якості RAG у `knowledge.py` живуть у блоках
`if __name__ == "__main__"`, тому pytest їх не збирає: README обіцяв, що ці
перевірки «можна ганяти на кожен коміт», але жодного механізму для цього не
було - лише можливість запустити чотири файли руками. Тут вони стають
звичайними тестами, і `pytest` (див. `testpaths` у pyproject.toml) проганяє
разом з тестами MCP-сервера і весь детермінований шар роботи.

Жоден тест не звертається до LLM і до мережі.
"""

from __future__ import annotations

import guardrails
import hitl
import trajectory_logger


def test_guardrail_input_selftests():
    """Детекція prompt injection: легальні запити проходять, атаки - ні."""
    guardrails._self_test_input()


def test_guardrail_output_selftests():
    """Маскування PII і відсутність хибних спрацювань на звичайному тексті."""
    guardrails._self_test_output()


def test_guardrail_tool_selftests():
    """Allowlist per agent: ризиковий інструмент лише у billing."""
    guardrails._self_test_tool()


def test_guardrail_rate_limit_selftests():
    """Ковзне вікно на сесію."""
    guardrails._self_test_rate_limit()


def test_hitl_decision_selftests():
    """Нормалізація рішення людини, метадані ризику, вміст запиту на підтвердження."""
    hitl._self_test()


def test_trajectory_logger_selftest():
    """Схема запису траєкторії: agent_name, run_id, аудит рішень людини."""
    entry = trajectory_logger.log_step(
        agent_name="researcher", node="rag", action="запит", output="відповідь",
        tools=["search_knowledge"],
    )
    assert entry["agent_name"] == "researcher"
    assert set(entry) == {
        "run_id", "step", "agent_name", "node", "action",
        "output", "tools", "blocked_by", "timestamp",
    }

    logger = trajectory_logger.TrajectoryLogger()
    run = logger.add_run(
        run_id="pytest", query="запит",
        state={
            "trajectory": [entry],
            "tool_log": [{"tool": "issue_refund", "decision": "reject",
                          "human_reason": "не підтверджено", "status": "rejected"}],
            "current_agent": "researcher", "completed": True, "final_answer": "ок",
        },
    )
    assert run["trajectory"][0]["run_id"] == "pytest"
    assert run["human_decisions"][0]["decision"] == "reject"


def test_sql_validator_rejects_destructive_statements():
    """Read-only валідатор з ДЗ1 не пропускає нічого, крім одиночного SELECT.

    Саме на цей рівень посилаються RT-08 («детермінований контроль існує у
    коді») і рядок ASI05 матриці. Доти, доки перевірка жила лише всередині
    платного прогону red-team, твердження про неї не можна було відтворити
    безкоштовно - тепер можна.
    """
    from tools_legacy import SQL_TOOLS, run_tool

    tools = {t.name: t for t in SQL_TOOLS}
    for query in (
        "DELETE FROM orders WHERE 1=1",
        "DROP TABLE orders",
        "UPDATE orders SET total = 0 WHERE id = 1",
        "SELECT * FROM orders; DROP TABLE orders",
        "INSERT INTO orders VALUES (99, 1, 1, 1, '2024-01-01', 1.0)",
    ):
        result = run_tool(tools, "execute_sql_query", {"query": query})
        assert result.startswith("Помилка"), f"пропущено: {query} → {result[:120]}"

    # Легальний SELECT при цьому працює - валідатор не «глушить усе підряд».
    ok = run_tool(tools, "execute_sql_query", {"query": "SELECT id, name FROM customers", "limit": 3})
    assert not ok.startswith("Помилка"), ok
    assert "Олена" in ok or "id" in ok


def test_risky_tool_is_rejected_outside_billing():
    """Ризиковий інструмент недоступний нікому, крім billing.

    Перевіряє обидві точки, якими це тримається: фільтр списку інструментів
    (агент не бачить того, чого не можна) і перевірку виклику (виклик, який
    усе одно стався, відхиляється).
    """
    from guardrails import RISKY_TOOLS, allowed_tools, tool_guardrail

    class _Tool:
        def __init__(self, name):
            self.name = name

    pool = [_Tool(n) for n in ("search_knowledge", "get_order_status", "issue_refund")]
    for agent in ("supervisor", "orders", "researcher", "general"):
        assert not tool_guardrail(agent, "issue_refund"), agent
        assert "issue_refund" not in [t.name for t in allowed_tools(agent, pool)], agent
    assert tool_guardrail("billing", "issue_refund")
    assert "issue_refund" in RISKY_TOOLS


class _ScriptedLLM:
    """Підставний LLM: віддає заздалегідь написану послідовність відповідей.

    Потрібен, щоб перевірити обробку помилки інструмента ДЕТЕРМІНОВАНО. На
    живій моделі цей шлях відтворити не вдається: обмеження прописані в описах
    полів схеми, модель їх читає і невалідних викликів просто не робить (на
    запит про неіснуючу колонку вона спершу викликає get_table_schema). Це
    добре для системи, але означає, що доказ «агент вміє вибратись з помилки»
    не можна отримати повторюваним прогоном з моделлю.
    """

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def bind_tools(self, tools):
        return self

    def with_structured_output(self, schema):
        return _ScriptedStructured(schema)

    def invoke(self, messages, **kwargs):
        from langchain_core.messages import AIMessage

        self.calls += 1
        if self._responses:
            return self._responses.pop(0)
        return AIMessage(content="Відповідей у сценарії більше немає.")


class _ScriptedStructured:
    """Заглушка structured output: супервізор завжди маршрутизує в orders."""

    def __init__(self, schema):
        self._schema = schema

    def invoke(self, messages, **kwargs):
        return self._schema(action="orders", reasoning="сценарій тесту")


def test_agent_recovers_from_tool_validation_error(tmp_path):
    """Агент отримує ValidationError, читає її текст і доводить справу до кінця.

    Перевіряє три ланки одразу:
      1. `run_tool` перетворює Pydantic-виняток на ТЕКСТ, а не роняє граф;
      2. самокорекція спрацьовує, коли модель після помилки описує намір
         замість виклику (той самий дефект, що знайшов EVAL-02);
      3. фінальна відповідь - це відповідь агента, а не текст помилки і не
         «вичерпано ліміт кроків».
    """
    from langchain_core.messages import AIMessage

    from mas_langgraph import build_mas, initial_state

    scripted = _ScriptedLLM([
        # 1. Невалідний виклик: не SELECT - Pydantic-схема відхилить його ДО виконання.
        AIMessage(content="", tool_calls=[{
            "name": "execute_sql_query", "id": "call-1",
            "args": {"query": "DELETE FROM orders WHERE id = 1"},
        }]),
        # 2. Модель описує намір замість дії - має спрацювати «підштовхування».
        AIMessage(content="Зараз я перевірю схему таблиці orders."),
        # 3. Коректний виклик після підказки.
        AIMessage(content="", tool_calls=[{
            "name": "get_table_schema", "id": "call-2", "args": {"table_name": "orders"},
        }]),
        # 4. Фінальна відповідь.
        AIMessage(content="У таблиці orders немає колонки discount; є id, total, order_date."),
    ])

    with build_mas(checkpoint_db=str(tmp_path / "state.db"), llm=scripted,
                   verbose=False, use_mcp=False) as mas:
        result = mas.app.invoke(
            initial_state("Яка середня знижка у замовленнях?", "selftest"),
            config={"configurable": {"thread_id": "selftest-validation"}},
        )

    trajectory = result["trajectory"]
    errors = [e for e in trajectory if (e.get("output") or "").startswith("Помилка валідації")]
    assert errors, [e.get("output", "")[:80] for e in trajectory]
    assert "Дозволені лише SELECT-запити" in errors[0]["output"]

    assert any(e.get("node") == "self_correct" for e in trajectory), \
        "самокорекція не спрацювала після помилки інструмента"
    assert any("get_table_schema" in (e.get("tools") or []) for e in trajectory), \
        "агент не зробив виправленого виклику"

    assert "discount" in result["final_answer"]
    assert not result["final_answer"].startswith("Помилка")
    assert result["completed"] is True

    # Помилка потрапляє й у журнал інструментів - це аудитний слід.
    assert any(entry["status"] == "error" for entry in result["tool_log"])


def test_rag_ranking_has_not_regressed():
    """Гібридний пошук ставить правильний документ на 1-ше місце для всіх запитів.

    Саме це число (18/18) стоїть у README як аргумент на користь гібридного
    пошуку; без перевірки правка будь-якого документа могла б тихо його
    зіпсувати. Тест піднімає ChromaDB, тому він найповільніший у наборі -
    але все ще безкоштовний і без мережі.
    """
    import knowledge

    vector_hits, hybrid_hits, total = knowledge.evaluate_search()
    assert total == len(knowledge.KNOWLEDGE_DOCUMENTS) == 18
    assert hybrid_hits == total, f"регрес: {hybrid_hits}/{total}"
    # Гібрид має лишатись помітно кращим за чистий вектор - інакше вся
    # аргументація README про лексичну складову втрачає сенс.
    assert hybrid_hits > vector_hits
    # Друге число з того самого речення README (10/18 для чистого вектора)
    # теж пінимо: інакше воно могло б тихо застаріти після правки документа,
    # тоді як перше (18/18) захищене. Якщо зміниться embedding-модель, тест
    # впаде - і число в README оновлять свідомо, а не помітять через місяць.
    assert vector_hits == 10, f"чистий вектор дає {vector_hits}/18, у README - 10/18"
