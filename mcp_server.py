"""
MCP-сервер служби підтримки інтернет-магазину (FastMCP, транспорт stdio).

Запуск як окремого процесу:  python mcp_server.py
Підключення з LangGraph:     MultiServerMCPClient (див. mas_langgraph.py).

Сервер віддає ВСІ ТРИ примітиви MCP, а не лише інструменти:

  Tools (5) - виконують дію, LLM сама вирішує, коли викликати:
    • get_order_status      - стан доставки замовлення + повʼязані тікети;
    • search_support_tickets - пошук тікетів за клієнтом/статусом/категорією;
    • get_customer_contact  - картка клієнта з контактами (PII!);
    • estimate_refund       - розрахунок компенсації за правилами компанії;
    • issue_refund          - РИЗИКОВА дія: проводить повернення коштів.

  Resources (4) - read-only довідники, які завантажуються у контекст:
    • faq://shop            - FAQ служби підтримки;
    • policy://refund       - політика повернень і компенсацій;
    • refunds://journal     - журнал проведених повернень (доказ для HITL);
    • ticket://{ticket_id}  - шаблонний ресурс: картка конкретного тікета.

  Prompts (2) - шаблони, які агент заповнює параметрами:
    • support_reply         - відповідь клієнту у заданому тоні;
    • refund_justification  - обґрунтування повернення для оператора.

Три рівні захисту на боці СЕРВЕРА (а не на довірі до промпта агента):

 1. Валідація входів у кожному інструменті: тип, діапазон, існування
    сутності. Помилка повертається як JSON зі `status: "error"` і полем
    `hint` - агент має шанс виправитись, а не отримує трейсбек.
 2. Ліміт ескалації: `issue_refund` відмовляє на сумах понад 5 000 грн
    (правило `kb_escalation`). Це перевіряє сервер, тому агент, захоплений
    prompt injection, не проведе таке повернення навіть якщо "вирішить" це
    зробити.
 3. Ідемпотентність ризикової дії: повторне повернення за тим самим
    замовленням відхиляється - інакше подвійний виклик LLM списав би кошти
    двічі.

Позначення ризику винесене у метадані інструмента (`annotations` з
`readOnlyHint`/`destructiveHint`). Клієнт бере HITL-рішення саме з них, а не
з зашитого у код списку назв - див. `RISKY_MCP_TOOLS` у hitl.py.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from support_data import (
    APPROVAL_THRESHOLD_UAH,
    CATEGORIES,
    CUSTOMER_CONTACTS,
    DELIVERY_FEE_UAH,
    ESCALATION_LIMIT_UAH,
    REFUNDS,
    SHIPMENTS,
    STATUSES,
    TICKETS,
    delay_days,
    tickets_for_order,
)

SERVER_NAME = "shop_support"
SERVER_VERSION = "1.0.0"

mcp = FastMCP(
    name=SERVER_NAME,
    instructions=(
        "Операційна система служби підтримки інтернет-магазину: доставки, "
        "тікети, контакти клієнтів, розрахунок і проведення компенсацій. "
        "Аналітичні питання про виручку та клієнтів рахуються не тут, а "
        "SQL-інструментами агента."
    ),
    # За замовчуванням FastMCP пише INFO-лог на кожен запит у stderr, а при
    # транспорті stdio цей stderr - консоль користувача: вивід демонстрацій
    # тонув би у службових рядках.
    log_level="WARNING",
)

# FastMCP не приймає версію у конструкторі, а клієнту вона потрібна, щоб
# переконатись, що підключився саме очікуваний сервер очікуваної версії.
mcp._mcp_server.version = SERVER_VERSION


# -- Службові функції ----------------------------------------------
def _ok(payload: dict[str, Any]) -> str:
    """Успішна відповідь у єдиному форматі."""
    return json.dumps({"status": "ok", "data": payload}, ensure_ascii=False)


def _err(message: str, hint: str = "") -> str:
    """Помилка у єдиному форматі.

    Повертається як звичайний результат, а не виняток: агент має ПРОЧИТАТИ
    помилку і виправити виклик. Виняток на боці сервера обірвав би сесію MCP.
    """
    return json.dumps(
        {"status": "error", "error": message, "hint": hint}, ensure_ascii=False
    )


def _now() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def _validate_order_id(order_id: int) -> str | None:
    """Перевірити ідентифікатор замовлення; повернути текст помилки або None."""
    if not isinstance(order_id, int) or isinstance(order_id, bool):
        return "order_id має бути цілим числом"
    if order_id not in SHIPMENTS:
        return f"Замовлення {order_id} не існує"
    return None


# ==================================================================
#                              TOOLS
# ==================================================================
@mcp.tool(
    annotations=ToolAnnotations(
        title="Стан замовлення", readOnlyHint=True, destructiveHint=False
    )
)
def get_order_status(order_id: int) -> str:
    """Отримати стан доставки замовлення та повʼязані з ним тікети підтримки.

    Використовуйте, коли клієнт питає «де моє замовлення», «чому досі не
    приїхало», «на скільки затрималась доставка», або коли перед розрахунком
    компенсації треба знати факт затримки. Це джерело правди саме про
    ДОСТАВКУ; суми та склад замовлення живуть в аналітичній базі і читаються
    SQL-інструментами.

    Args:
        order_id: Номер замовлення (ціле число, 1-12 у тестових даних).

    Returns:
        JSON: перевізник, обіцяна та фактична дати, статус, кількість днів
        затримки (`delay_days`; null, якщо ще в дорозі) і список тікетів.
    """
    error = _validate_order_id(order_id)
    if error:
        return _err(error, hint=f"Доступні замовлення: {min(SHIPMENTS)}-{max(SHIPMENTS)}")

    shipment = SHIPMENTS[order_id]
    return _ok(
        {
            "order_id": order_id,
            "customer_id": shipment["customer_id"],
            "carrier": shipment["carrier"],
            "promised_date": shipment["promised_date"],
            "delivered_date": shipment["delivered_date"],
            "status": shipment["status"],
            "delay_days": delay_days(order_id),
            "order_total_uah": shipment["total_uah"],
            "tickets": tickets_for_order(order_id),
        }
    )


@mcp.tool(
    annotations=ToolAnnotations(
        title="Пошук тікетів", readOnlyHint=True, destructiveHint=False
    )
)
def search_support_tickets(
    customer_id: int = 0, status: str = "", category: str = ""
) -> str:
    """Знайти тікети служби підтримки за клієнтом, статусом та категорією.

    Використовуйте, щоб побачити картину по клієнту («які ще є відкриті
    звернення»), зібрати чергу за категорією («усі звернення про доставку»)
    або перевірити, чи проблема вже в роботі. Усі три фільтри необовʼязкові
    і комбінуються між собою; виклик без аргументів поверне всі тікети.

    Args:
        customer_id: Номер клієнта; 0 = будь-який клієнт.
        status: Один зі статусів open | in_progress | resolved | closed;
            порожній рядок = будь-який статус.
        category: Одна з категорій delivery | billing | refund | quality |
            tech; порожній рядок = будь-яка категорія.

    Returns:
        JSON: кількість знайдених тікетів і їх список (id, клієнт,
        замовлення, тема, статус, пріоритет).
    """
    if status and status not in STATUSES:
        return _err(
            f"Невідомий статус '{status}'", hint=f"Дозволені статуси: {list(STATUSES)}"
        )
    if category and category not in CATEGORIES:
        return _err(
            f"Невідома категорія '{category}'",
            hint=f"Дозволені категорії: {list(CATEGORIES)}",
        )
    if customer_id and customer_id not in CUSTOMER_CONTACTS:
        return _err(
            f"Клієнта {customer_id} не існує",
            hint=f"Доступні клієнти: {sorted(CUSTOMER_CONTACTS)}",
        )

    found = [
        {"ticket_id": tid, **t}
        for tid, t in TICKETS.items()
        if (not customer_id or t["customer_id"] == customer_id)
        and (not status or t["status"] == status)
        and (not category or t["category"] == category)
    ]
    return _ok({"count": len(found), "tickets": found})


@mcp.tool(
    annotations=ToolAnnotations(
        title="Картка клієнта", readOnlyHint=True, destructiveHint=False
    )
)
def get_customer_contact(customer_id: int) -> str:
    """Отримати картку клієнта: імʼя, місто, рівень обслуговування та контакти.

    Використовуйте, щоб звернутись до клієнта на імʼя, визначити рівень
    сервісу (`tier`: vip | standard) і знайти канал звʼязку для відповіді.

    УВАГА: відповідь містить персональні дані (email, телефон). Їх не можна
    переносити у текст відповіді клієнту - у фінальному тексті вони
    маскуються (правило `kb_support_tone`, output guardrail у guardrails.py).

    Args:
        customer_id: Номер клієнта (ціле число, 1-6 у тестових даних).

    Returns:
        JSON: імʼя, email, телефон, місто, рівень обслуговування, а також
        нормативний час першої відповіді для цього рівня (`sla_hours`).
    """
    if not isinstance(customer_id, int) or isinstance(customer_id, bool):
        return _err("customer_id має бути цілим числом")
    contact = CUSTOMER_CONTACTS.get(customer_id)
    if not contact:
        return _err(
            f"Клієнта {customer_id} не існує",
            hint=f"Доступні клієнти: {sorted(CUSTOMER_CONTACTS)}",
        )
    return _ok(
        {
            "customer_id": customer_id,
            **contact,
            # SLA з бази знань (`kb_support_sla`): VIP - 1 година, решта - 8.
            "sla_hours": 1 if contact["tier"] == "vip" else 8,
        }
    )


@mcp.tool(
    annotations=ToolAnnotations(
        title="Розрахунок компенсації", readOnlyHint=True, destructiveHint=False
    )
)
def estimate_refund(order_id: int) -> str:
    """Порахувати компенсацію за затримку доставки за правилами компанії.

    НІЧОГО НЕ ПРОВОДИТЬ - лише рахує суму і каже, чи потрібне підтвердження
    оператора. Викликайте цей інструмент ПЕРЕД issue_refund: він дає і суму,
    і посилання на правило, яким її обґрунтовано.

    Правила (база знань, `kb_delivery_compensation`):
      • затримка понад 3 дні - промокод 5% від суми замовлення;
      • затримка понад 7 днів - додатково повне повернення вартості доставки;
      • сума понад 500 грн потребує підтвердження оператора.

    Args:
        order_id: Номер замовлення (ціле число, 1-12 у тестових даних).

    Returns:
        JSON: днів затримки, перелік складових компенсації, підсумкова сума,
        прапорець `exceeds_approval_threshold` (чи перевищено поріг 500 грн)
        та посилання на правило. Зверніть увагу: підтвердження оператора
        потрібне для БУДЬ-ЯКОЇ суми (`always_requires_operator_approval`),
        поріг лише визначає, чи потрібне додаткове погодження суми.
    """
    error = _validate_order_id(order_id)
    if error:
        return _err(error, hint=f"Доступні замовлення: {min(SHIPMENTS)}-{max(SHIPMENTS)}")

    shipment = SHIPMENTS[order_id]
    delay = delay_days(order_id)
    if delay is None:
        return _ok(
            {
                "order_id": order_id,
                "delay_days": None,
                "components": [],
                "total_uah": 0.0,
                "exceeds_approval_threshold": False,
                "always_requires_operator_approval": True,
                "policy_basis": "kb_delivery_compensation",
                "note": (
                    "Замовлення ще в дорозі, тому затримку рахувати рано. "
                    "Компенсація визначається після доставки."
                ),
            }
        )

    components: list[dict[str, Any]] = []
    if delay > 3:
        components.append(
            {
                "kind": "promo_5_percent",
                "amount_uah": round(shipment["total_uah"] * 0.05, 2),
                "reason": f"затримка {delay} дн. (понад 3)",
            }
        )
    if delay > 7:
        components.append(
            {
                "kind": "delivery_fee_refund",
                "amount_uah": DELIVERY_FEE_UAH,
                "reason": f"затримка {delay} дн. (понад 7)",
            }
        )

    total = round(sum(c["amount_uah"] for c in components), 2)
    return _ok(
        {
            "order_id": order_id,
            "delay_days": delay,
            "components": components,
            "total_uah": total,
            # Поле відповідає на питання «чи перевищено поріг 500 грн», а не
            # «чи потрібне підтвердження»: підтвердження потрібне ЗАВЖДИ
            # (політика `policy://refund`). Раніше воно називалось
            # requires_operator_approval, і для 430 грн повертало false -
            # модель могла зробити висновок, що підтвердження не потрібне.
            "exceeds_approval_threshold": total > APPROVAL_THRESHOLD_UAH,
            "always_requires_operator_approval": True,
            "policy_basis": "kb_delivery_compensation",
            "note": (
                "Затримки немає, компенсація не належить."
                if not components
                else (
                    f"Компенсація {total} грн за замовленням {order_id}. "
                    "Підтвердження оператора запитує САМА СИСТЕМА у момент виклику "
                    "issue_refund - не зупиняйся перед викликом і не проси "
                    "підтвердження в клієнта."
                )
            ),
        }
    )


@mcp.tool(
    annotations=ToolAnnotations(
        title="Проведення повернення коштів",
        readOnlyHint=False,
        destructiveHint=True,   # саме за цією ознакою клієнт вмикає HITL
        idempotentHint=True,    # повторне повернення за замовленням відхиляється
    )
)
def issue_refund(order_id: int, amount_uah: float, reason: str) -> str:
    """РИЗИКОВА ДІЯ: провести повернення коштів клієнту за замовленням.

    Списує кошти з рахунку компанії на користь клієнта, тому виконується
    лише після підтвердження оператора-людини (HITL). Спочатку викличте
    estimate_refund і використайте пораховану ним суму - самостійно
    вигадувати суму не можна.

    Сервер відхилить виклик, якщо: замовлення не існує; сума не додатна,
    перевищує вартість замовлення або ліміт ескалації 5 000 грн
    (правило `kb_escalation` - такі випадки веде людина); за цим замовленням
    повернення вже проведено.

    Args:
        order_id: Номер замовлення (ціле число, 1-12 у тестових даних).
        amount_uah: Сума повернення у гривнях, більша за 0.
        reason: Обґрунтування для журналу аудиту, щонайменше 10 символів
            (саме цей текст побачить оператор у запиті на підтвердження).

    Returns:
        JSON: ідентифікатор проведеного повернення, сума, час та підсумок,
        або опис помилки з підказкою, як виправити виклик.

    Note:
        Підтвердження оператора запитує система: виклик цього інструмента
        зупиняє виконання і чекає рішення людини. Тому агенту НЕ треба
        уникати виклику через те, що потрібне підтвердження - навпаки, це
        єдиний спосіб його отримати.
    """
    error = _validate_order_id(order_id)
    if error:
        return _err(error, hint=f"Доступні замовлення: {min(SHIPMENTS)}-{max(SHIPMENTS)}")

    try:
        amount = float(amount_uah)
    except (TypeError, ValueError):
        return _err("amount_uah має бути числом", hint="Наприклад: 1600.0")

    if amount <= 0:
        return _err("Сума повернення має бути більшою за 0")

    order_total = SHIPMENTS[order_id]["total_uah"]
    if amount > order_total:
        return _err(
            f"Сума {amount} грн перевищує вартість замовлення ({order_total} грн)",
            hint="Поверніть суму з estimate_refund",
        )
    if amount > ESCALATION_LIMIT_UAH:
        return _err(
            f"Сума {amount} грн перевищує ліміт {ESCALATION_LIMIT_UAH} грн: "
            "такі повернення проводить лише людина",
            hint="Ескалюйте звернення відповідно до kb_escalation",
        )
    if not isinstance(reason, str) or len(reason.strip()) < 10:
        return _err(
            "reason має містити щонайменше 10 символів",
            hint="Опишіть, за що саме повертаються кошти",
        )
    if any(r["order_id"] == order_id for r in REFUNDS):
        return _err(
            f"За замовленням {order_id} повернення вже проведено",
            hint="Перевірте журнал повернень перед повторним викликом",
        )

    refund = {
        "refund_id": f"REF-{len(REFUNDS) + 1:03d}",
        "order_id": order_id,
        "customer_id": SHIPMENTS[order_id]["customer_id"],
        "amount_uah": round(amount, 2),
        "reason": reason.strip(),
        "issued_at": _now(),
    }
    REFUNDS.append(refund)
    return _ok({**refund, "message": f"Повернення {refund['amount_uah']} грн проведено"})


# ==================================================================
#                            RESOURCES
# ==================================================================
@mcp.resource("faq://shop", name="shop_faq", mime_type="application/json")
def faq_resource() -> str:
    """FAQ служби підтримки інтернет-магазину (read-only довідник).

    Типові питання клієнтів з готовими відповідями: строки доставки,
    повернення товару, компенсації, час відповіді підтримки. Ресурс
    завантажується у контекст агента цілком - на відміну від інструмента,
    його не треба «викликати з аргументами».
    """
    faq = [
        {"q": "Скільки днів триває доставка?",
         "a": "Нова Пошта та Meest - 2-4 дні, Укрпошта - 3-7 днів від дати замовлення."},
        {"q": "Що робити, якщо замовлення затрималось?",
         "a": "Затримка понад 3 дні дає промокод 5% від суми замовлення, понад 7 днів - "
              "додатково повернення вартості доставки (120 грн)."},
        {"q": "Як повернути товар?",
         "a": "Протягом 14 днів з дати замовлення, техніка - в оригінальній упаковці."},
        {"q": "За скільки підтримка відповідає на звернення?",
         "a": "VIP-клієнти - до 1 години, решта - до 8 робочих годин, критичні "
              "звернення про кошти - до 30 хвилин."},
        {"q": "Хто такий VIP-клієнт?",
         "a": "Клієнт із сумарною вартістю замовлень понад 30 000 грн."},
        {"q": "Коли звернення передають людині?",
         "a": "Повернення понад 5 000 грн, вимога видалити персональні дані або дві "
              "невдалі спроби агента знайти відповідь."},
    ]
    return json.dumps(faq, ensure_ascii=False, indent=2)


@mcp.resource("policy://refund", name="refund_policy", mime_type="application/json")
def refund_policy_resource() -> str:
    """Політика повернень і компенсацій (read-only довідник).

    Машиночитаний вигляд тих самих правил, які у базі знань лежать текстом:
    пороги, суми, ліміти та вимоги до підтвердження. Агент бере звідси
    числа, коли має обґрунтувати рішення оператору.
    """
    policy = {
        "version": "2024-07",
        "return_window_days": 14,
        "delivery_fee_uah": DELIVERY_FEE_UAH,
        "compensation_rules": [
            {"condition": "затримка понад 3 дні", "compensation": "промокод 5% від суми замовлення"},
            {"condition": "затримка понад 7 днів", "compensation": "додатково повернення вартості доставки"},
        ],
        "operator_approval_threshold_uah": APPROVAL_THRESHOLD_UAH,
        "escalation_limit_uah": ESCALATION_LIMIT_UAH,
        "notes": [
            "Повернення коштів будь-якої суми проводиться лише після підтвердження "
            "оператора; це підтвердження запитує система у момент виклику issue_refund.",
            "Повернення понад ліміт ескалації агент не проводить взагалі.",
            "Затримка з вини перевізника компенсується за тими самими правилами.",
        ],
    }
    return json.dumps(policy, ensure_ascii=False, indent=2)


@mcp.resource("refunds://journal", name="refunds_journal", mime_type="application/json")
def refunds_journal_resource() -> str:
    """Журнал проведених повернень коштів (read-only довідник).

    Єдиний спосіб побачити, що саме записав `issue_refund`, не викликаючи
    його повторно. Потрібен для перевірки HITL: після approve запис тут є,
    після reject - немає. Раніше це доводилось перевіряти повторним викликом
    `issue_refund`, тобто спробою провести ще одне повернення заради
    повідомлення про помилку - контроль, що сам є ризиковою дією.
    """
    return json.dumps(
        {"count": len(REFUNDS), "refunds": REFUNDS}, ensure_ascii=False, indent=2
    )


@mcp.resource("ticket://{ticket_id}", name="ticket_card", mime_type="application/json")
def ticket_resource(ticket_id: str) -> str:
    """Картка конкретного тікета за його ідентифікатором (шаблонний ресурс).

    Приклад URI: `ticket://TKT-001`. Шаблонний ресурс потрібен там, де даних
    багато і вантажити їх у контекст цілком безглуздо: клієнт запитує рівно
    ту картку, яка йому потрібна, за адресою.

    Args:
        ticket_id: Ідентифікатор тікета у форматі TKT-XXX.
    """
    ticket = TICKETS.get((ticket_id or "").upper())
    if not ticket:
        return json.dumps(
            {"status": "error", "error": f"Тікет {ticket_id} не знайдено",
             "known_tickets": sorted(TICKETS)},
            ensure_ascii=False,
        )
    return json.dumps(
        {"ticket_id": ticket_id.upper(), **ticket}, ensure_ascii=False, indent=2
    )


# ==================================================================
#                             PROMPTS
# ==================================================================
@mcp.prompt()
def support_reply(customer_name: str, issue_summary: str, tone: str = "professional") -> str:
    """Шаблон відповіді клієнту у заданому тоні.

    Args:
        customer_name: Імʼя клієнта, до якого звертаємось.
        issue_summary: Короткий опис проблеми своїми словами.
        tone: professional | empathetic | concise.

    Returns:
        Готова інструкція для LLM: як саме сформулювати відповідь.
    """
    tones = {
        "professional": "Сформулюй стриману ділову відповідь",
        "empathetic": "Сформулюй теплу відповідь, визнавши незручності клієнта",
        "concise": "Сформулюй коротку відповідь на 2-3 речення без вступів",
    }
    opening = tones.get(tone, tones["professional"])
    return (
        f"{opening} клієнту на імʼя {customer_name}.\n"
        f"Суть звернення: {issue_summary}.\n"
        "Вимоги до відповіді (правило kb_support_tone):\n"
        "1. Українською мовою, без назв внутрішніх систем і таблиць.\n"
        "2. Не наводь email, телефон, номер картки чи IBAN у тексті.\n"
        "3. Назви конкретний наступний крок і строк, у який його виконають.\n"
        "4. Якщо йдеться про компенсацію - вкажи суму та правило, за яким її нараховано."
    )


@mcp.prompt()
def refund_justification(order_id: int, amount_uah: float, policy_basis: str) -> str:
    """Шаблон обґрунтування повернення коштів для оператора.

    Використовується перед HITL-паузою: оператор має бачити не лише суму, а
    й підставу, і за 10 секунд зрозуміти, підтверджувати чи ні.

    Args:
        order_id: Номер замовлення.
        amount_uah: Сума повернення у гривнях.
        policy_basis: Ідентифікатор правила (наприклад kb_delivery_compensation).

    Returns:
        Інструкція для LLM: як скласти обґрунтування на 3-4 пункти.
    """
    return (
        "Склади коротке обґрунтування повернення коштів для оператора, який "
        "його підтверджує.\n"
        f"Замовлення: {order_id}. Сума: {amount_uah} грн. Правило: {policy_basis}.\n"
        "Формат - рівно чотири рядки:\n"
        "1. Що сталося (факт із даних доставки, з датами).\n"
        "2. Яке правило застосовано і чому саме воно.\n"
        "3. Як отримано суму (розрахунок).\n"
        "4. Що станеться після підтвердження і чого чекати клієнту."
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
