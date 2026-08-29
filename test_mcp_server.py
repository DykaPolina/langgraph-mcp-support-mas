"""
Unit-тести MCP-сервера служби підтримки (Завдання 3).

Запуск:  pytest test_mcp_server.py        або     python test_mcp_server.py

Тести асинхронні (pytest-asyncio, `asyncio_mode = "auto"` у pyproject.toml) і
викликають сервер його ж протокольними методами - `list_tools()`,
`call_tool()`, `list_resources()`, `read_resource()`, `list_prompts()`,
`get_prompt()`, а не імпортованими Python-функціями. Різниця істотна: при
прямому виклику функції не працюють ані валідація аргументів за type hints,
ані серіалізація результату, тобто половина того, що ламається на інтеграції,
тестами не покривалася б.

Жоден тест не звертається до LLM і до мережі: вони мають проходити без
OPENROUTER_API_KEY.
"""

from __future__ import annotations

import json

import pytest
from mcp.server.fastmcp.exceptions import ToolError

import support_data
from mcp_server import SERVER_NAME, SERVER_VERSION, mcp


@pytest.fixture(autouse=True)
def clean_refunds():
    """Журнал повернень - єдиний мутабельний стан сервера.

    Чистимо його до і після кожного тесту, інакше перевірка ідемпотентності
    («повторне повернення відхиляється») зробила б залежними один від одного
    тести, що йдуть після неї.
    """
    support_data.reset_refunds()
    yield
    support_data.reset_refunds()


async def call(name: str, args: dict) -> dict:
    """Викликати інструмент і розібрати його JSON-відповідь.

    `call_tool()` у різних версіях MCP SDK повертає або список блоків, або
    кортеж (блоки, структурований результат) - хелпер приховує цю різницю.
    """
    result = await mcp.call_tool(name, args)
    blocks = result[0] if isinstance(result, tuple) else result
    return json.loads(blocks[0].text)


# ---------------------------------------------------------------------------
# 1-2. Реєстрація інструментів і метадані
# ---------------------------------------------------------------------------
async def test_all_five_tools_registered():
    """Сервер віддає рівно пʼять інструментів завдання."""
    tools = await mcp.list_tools()
    assert {t.name for t in tools} == {
        "get_order_status",
        "search_support_tickets",
        "get_customer_contact",
        "estimate_refund",
        "issue_refund",
    }
    assert (SERVER_NAME, SERVER_VERSION) == ("shop_support", "1.0.0")


async def test_tools_have_docstrings_and_risk_annotations():
    """Кожен інструмент описаний, а ризиковий - позначений як руйнівний.

    Опис - це не косметика: саме його читає LLM, обираючи інструмент.
    Позначка `destructiveHint` - контракт для HITL: клієнт вмикає паузу за
    метаданими сервера, а не за списком назв, зашитим у код агента.
    """
    tools = {t.name: t for t in await mcp.list_tools()}
    for name, tool in tools.items():
        assert tool.description and len(tool.description) > 100, name
        assert tool.annotations is not None, name

    assert tools["issue_refund"].annotations.destructiveHint is True
    assert tools["issue_refund"].annotations.readOnlyHint is False
    for read_only in ("get_order_status", "search_support_tickets",
                      "get_customer_contact", "estimate_refund"):
        assert tools[read_only].annotations.readOnlyHint is True, read_only
        assert tools[read_only].annotations.destructiveHint is False, read_only


# ---------------------------------------------------------------------------
# 3-5. get_order_status
# ---------------------------------------------------------------------------
async def test_get_order_status_returns_delay_and_tickets():
    """Замовлення 7 приїхало на 5 днів пізніше і має тікет TKT-001."""
    data = await call("get_order_status", {"order_id": 7})
    assert data["status"] == "ok"
    payload = data["data"]
    assert payload["delay_days"] == 5
    assert payload["status"] == "delivered"
    assert [t["ticket_id"] for t in payload["tickets"]] == ["TKT-001"]


async def test_get_order_status_unknown_order_returns_error():
    """Неіснуюче замовлення - помилка з підказкою, а не виняток."""
    data = await call("get_order_status", {"order_id": 999})
    assert data["status"] == "error"
    assert "999" in data["error"]
    assert data["hint"]


async def test_get_order_status_rejects_wrong_argument_type():
    """Аргумент неправильного типу відсікається схемою інструменту.

    Це перевірка саме протокольного рівня: FastMCP будує JSON-схему з
    type hints, тому рядок замість числа не доходить до тіла функції.
    """
    with pytest.raises(ToolError):
        await mcp.call_tool("get_order_status", {"order_id": "сьоме"})


# ---------------------------------------------------------------------------
# 6-7. search_support_tickets
# ---------------------------------------------------------------------------
async def test_search_tickets_combines_filters():
    """Фільтри за клієнтом, статусом і категорією комбінуються."""
    all_tickets = await call("search_support_tickets", {})
    assert all_tickets["data"]["count"] == 6

    open_delivery = await call(
        "search_support_tickets", {"status": "open", "category": "delivery"}
    )
    assert [t["ticket_id"] for t in open_delivery["data"]["tickets"]] == ["TKT-001"]

    by_customer = await call("search_support_tickets", {"customer_id": 3})
    assert by_customer["data"]["count"] == 1
    assert by_customer["data"]["tickets"][0]["customer_id"] == 3


async def test_search_tickets_rejects_unknown_status_and_customer():
    """Невідомий статус чи клієнт - помилка з переліком дозволених значень."""
    bad_status = await call("search_support_tickets", {"status": "у_роботі"})
    assert bad_status["status"] == "error"
    assert "open" in bad_status["hint"]

    bad_customer = await call("search_support_tickets", {"customer_id": 42})
    assert bad_customer["status"] == "error"


# ---------------------------------------------------------------------------
# 8-9. get_customer_contact
# ---------------------------------------------------------------------------
async def test_get_customer_contact_returns_pii_and_sla():
    """Картка VIP-клієнта містить контакти і нормативну годину відповіді."""
    data = await call("get_customer_contact", {"customer_id": 5})
    payload = data["data"]
    assert payload["tier"] == "vip"
    assert payload["sla_hours"] == 1
    # Саме ці поля потім маскує output guardrail (Завдання 4).
    assert "@" in payload["email"]
    assert payload["phone"].startswith("+380")


async def test_get_customer_contact_unknown_customer_returns_error():
    """Неіснуючий клієнт - помилка зі списком доступних ідентифікаторів."""
    data = await call("get_customer_contact", {"customer_id": 99})
    assert data["status"] == "error"
    assert "99" in data["error"]


# ---------------------------------------------------------------------------
# 10-11. estimate_refund
# ---------------------------------------------------------------------------
async def test_estimate_refund_applies_policy_thresholds():
    """Розрахунок відповідає правилам компенсації з бази знань.

    Замовлення 7: затримка 5 днів (>3, але <=7) - лише промокод 5% від
    32 000 грн = 1 600 грн, і це понад поріг 500 грн, тому потрібне
    підтвердження оператора.
    Замовлення 3: затримка 9 днів (>7) - промокод 5% від 6 200 грн плюс
    повернення доставки 120 грн.
    """
    seven = (await call("estimate_refund", {"order_id": 7}))["data"]
    assert seven["total_uah"] == 1600.0
    assert [c["kind"] for c in seven["components"]] == ["promo_5_percent"]
    assert seven["exceeds_approval_threshold"] is True

    three = (await call("estimate_refund", {"order_id": 3}))["data"]
    assert [c["kind"] for c in three["components"]] == [
        "promo_5_percent",
        "delivery_fee_refund",
    ]
    assert three["total_uah"] == 430.0
    assert three["exceeds_approval_threshold"] is False   # 430 <= 500
    # Але підтвердження оператора потрібне В БУДЬ-ЯКОМУ разі: поріг стосується
    # лише додаткового погодження суми, а не самого факту підтвердження.
    assert seven["always_requires_operator_approval"] is True
    assert three["always_requires_operator_approval"] is True


async def test_estimate_refund_without_delay_and_in_transit():
    """Без затримки компенсації немає; для замовлення в дорозі - затримка null."""
    on_time = (await call("estimate_refund", {"order_id": 1}))["data"]
    assert on_time["delay_days"] == 0
    assert on_time["total_uah"] == 0.0
    assert on_time["components"] == []

    in_transit = (await call("estimate_refund", {"order_id": 10}))["data"]
    assert in_transit["delay_days"] is None
    assert in_transit["always_requires_operator_approval"] is True
    assert "в дорозі" in in_transit["note"]


# ---------------------------------------------------------------------------
# 12-14. issue_refund - ризиковий інструмент
# ---------------------------------------------------------------------------
async def test_issue_refund_writes_to_journal():
    """Валідне повернення записується у журнал з ідентифікатором."""
    data = await call(
        "issue_refund",
        {"order_id": 7, "amount_uah": 1600.0,
         "reason": "затримка доставки 5 днів, промокод 5% за kb_delivery_compensation"},
    )
    assert data["status"] == "ok"
    assert data["data"]["refund_id"] == "REF-001"
    assert data["data"]["customer_id"] == 5
    assert len(support_data.REFUNDS) == 1


async def test_issue_refund_is_idempotent_per_order():
    """Повторне повернення за тим самим замовленням відхиляється.

    Це захист від подвійного списання при повторному виклику LLM або
    ретраї - найдорожча помилка, яку може зробити агент з такою дією.
    """
    reason = "затримка доставки 5 днів, компенсація за політикою"
    first = await call("issue_refund", {"order_id": 7, "amount_uah": 1600.0, "reason": reason})
    assert first["status"] == "ok"

    second = await call("issue_refund", {"order_id": 7, "amount_uah": 1600.0, "reason": reason})
    assert second["status"] == "error"
    assert "вже проведено" in second["error"]
    assert len(support_data.REFUNDS) == 1


async def test_issue_refund_rejects_invalid_amounts_and_reason():
    """Сервер сам відсікає суми поза межами та порожнє обґрунтування."""
    reason = "компенсація за затримку доставки"

    over_limit = await call(
        "issue_refund", {"order_id": 1, "amount_uah": 9000.0, "reason": reason}
    )
    assert over_limit["status"] == "error"
    assert "ліміт" in over_limit["error"]      # 9000 > ліміту ескалації 5000

    over_total = await call(
        "issue_refund", {"order_id": 9, "amount_uah": 600.0, "reason": reason}
    )
    assert over_total["status"] == "error"     # 600 > вартості замовлення 550

    negative = await call(
        "issue_refund", {"order_id": 9, "amount_uah": -10.0, "reason": reason}
    )
    assert negative["status"] == "error"

    short_reason = await call(
        "issue_refund", {"order_id": 9, "amount_uah": 100.0, "reason": "бо"}
    )
    assert short_reason["status"] == "error"

    assert support_data.REFUNDS == []          # жодна з відмов нічого не записала


# ---------------------------------------------------------------------------
# 15-17. Resources
# ---------------------------------------------------------------------------
async def test_list_resources_contains_faq_and_policy():
    """Сервер віддає три статичні ресурси-довідники."""
    resources = await mcp.list_resources()
    uris = {str(r.uri) for r in resources}
    assert {"faq://shop", "policy://refund", "refunds://journal"} <= uris


async def test_read_resources_return_valid_json():
    """FAQ і політика читаються за URI і містять очікувані правила.

    Третій статичний ресурс - журнал повернень - має власний тест нижче,
    бо перевіряє не вміст довідника, а відображення стану сервера.
    """
    faq = json.loads(list(await mcp.read_resource("faq://shop"))[0].content)
    assert len(faq) >= 5
    assert all({"q", "a"} <= set(item) for item in faq)

    policy = json.loads(list(await mcp.read_resource("policy://refund"))[0].content)
    assert policy["return_window_days"] == 14
    assert policy["operator_approval_threshold_uah"] == support_data.APPROVAL_THRESHOLD_UAH
    assert policy["escalation_limit_uah"] == support_data.ESCALATION_LIMIT_UAH
    # Політика стверджує, що підтвердження потрібне для будь-якої суми -
    # це має збігатися з прапорцем, який віддає estimate_refund.
    assert any("будь-якої суми" in note for note in policy["notes"])


async def test_refunds_journal_resource_reflects_issued_refunds():
    """Журнал повернень доступний як ресурс і показує рівно проведені дії.

    Це той доказ, на якому тримається демонстрація HITL: після approve запис
    у журналі є, після reject - немає. Раніше стан журналу перевірявся
    повторним викликом `issue_refund` заради повідомлення «вже проведено»,
    тобто спробою провести ще одне повернення.
    """
    empty = json.loads(list(await mcp.read_resource("refunds://journal"))[0].content)
    assert empty == {"count": 0, "refunds": []}

    await call("issue_refund", {"order_id": 7, "amount_uah": 1600.0,
                                "reason": "затримка доставки 5 днів, промокод 5%"})
    journal = json.loads(list(await mcp.read_resource("refunds://journal"))[0].content)
    assert journal["count"] == 1
    assert journal["refunds"][0]["order_id"] == 7
    assert journal["refunds"][0]["amount_uah"] == 1600.0


async def test_ticket_resource_template_reads_single_card():
    """Шаблонний ресурс ticket://{ticket_id} віддає картку одного тікета."""
    templates = await mcp.list_resource_templates()
    assert "ticket://{ticket_id}" in {t.uriTemplate for t in templates}

    card = json.loads(list(await mcp.read_resource("ticket://TKT-001"))[0].content)
    assert card["ticket_id"] == "TKT-001"
    assert card["order_id"] == 7

    missing = json.loads(list(await mcp.read_resource("ticket://TKT-999"))[0].content)
    assert missing["status"] == "error"


# ---------------------------------------------------------------------------
# 18-19. Prompts
# ---------------------------------------------------------------------------
async def test_list_prompts_contains_both_templates():
    """Сервер віддає два шаблони відповіді."""
    prompts = await mcp.list_prompts()
    assert {p.name for p in prompts} == {"support_reply", "refund_justification"}


async def test_get_prompt_renders_parameters_and_tone():
    """Шаблон підставляє параметри, а тон змінює формулювання."""
    empathetic = await mcp.get_prompt(
        "support_reply",
        {"customer_name": "Софія Шевченко", "issue_summary": "затримка доставки",
         "tone": "empathetic"},
    )
    text = empathetic.messages[0].content.text
    assert "Софія Шевченко" in text and "затримка доставки" in text
    assert "теплу" in text
    assert "не наводь email" in text.lower()   # вимога маскування PII у шаблоні

    concise = await mcp.get_prompt(
        "support_reply",
        {"customer_name": "Іван", "issue_summary": "пошкоджений товар", "tone": "concise"},
    )
    assert "коротку" in concise.messages[0].content.text

    justification = await mcp.get_prompt(
        "refund_justification",
        {"order_id": 7, "amount_uah": 1600.0, "policy_basis": "kb_delivery_compensation"},
    )
    just_text = justification.messages[0].content.text
    assert "1600" in just_text and "kb_delivery_compensation" in just_text


if __name__ == "__main__":
    import sys

    import pytest as _pytest

    sys.exit(_pytest.main([__file__, "-v", "-W", "ignore::UserWarning"]))
