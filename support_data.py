"""
Дані операційної системи служби підтримки (сторона MCP-сервера).

Чому це ОКРЕМИЙ від [db.py](db.py) набір даних, а не ще одна таблиця у тій
самій базі: MCP-сервер за протоколом запускається як окремий процес
([mcp_server.py](mcp_server.py), транспорт stdio), тому він фізично не бачить
in-memory SQLite агента. Це не обмеження реалізації, а те, заради чого MCP і
потрібен: аналітична база магазину і система тікетів - різні системи з
різними власниками, і агент ходить у другу через стандартизований протокол,
а не через спільну змінну в пам'яті.

Зв'язок між двома системами - спільні ідентифікатори: `customer_id` та
`order_id` тут ті самі, що `customers.id` та `orders.id` у db.py. Саме через
них MAS склеює відповідь: SQL-агент бачить, що замовлення №7 коштувало
32 000 грн, а MCP-інструмент - що воно приїхало на 5 днів пізніше.

Дані навмисно містять персональні (email, телефон): без них не було б на
чому показати output guardrail з Завдання 4, який маскує PII у відповіді.
"""

from __future__ import annotations

from datetime import date

# Вартість доставки одна для всіх замовлень - у тестових даних магазину
# немає окремої колонки для неї.
DELIVERY_FEE_UAH = 120.0

# Поріг з бази знань (`kb_delivery_compensation`): компенсація понад цю суму
# потребує підтвердження оператора. Значення продубльоване тут свідомо -
# MCP-сервер не має мережевого доступу до бази знань агента, а правило має
# виконуватись на стороні системи, а не на довірі до промпта.
APPROVAL_THRESHOLD_UAH = 500.0

# Поріг ескалації з `kb_escalation`: повернення понад 5 000 грн агент не
# може провести навіть із підтвердженням оператора у чаті - потрібна
# ескалація. Сервер відмовляє сам, це не рекомендація для LLM.
ESCALATION_LIMIT_UAH = 5000.0

STATUSES = ("open", "in_progress", "resolved", "closed")
CATEGORIES = ("delivery", "billing", "refund", "quality", "tech")

# -- Контакти клієнтів (PII) ---------------------------------------
# tier рахується за правилом kb_vip_definition (сума замовлень > 30 000 грн):
# VIP - клієнти 1 (33 100 грн) та 5 (35 350 грн).
CUSTOMER_CONTACTS: dict[int, dict[str, str]] = {
    1: {"name": "Олена Коваль", "email": "olena.koval@example.com",
        "phone": "+380501234567", "city": "Kyiv", "tier": "vip"},
    2: {"name": "Іван Петренко", "email": "ivan.petrenko@example.com",
        "phone": "+380671112233", "city": "Lviv", "tier": "standard"},
    3: {"name": "Марія Бондар", "email": "mariia.bondar@example.com",
        "phone": "+380932223344", "city": "Kyiv", "tier": "standard"},
    4: {"name": "Андрій Мельник", "email": "andrii.melnyk@example.com",
        "phone": "+380633334455", "city": "Odesa", "tier": "standard"},
    5: {"name": "Софія Шевченко", "email": "sofiia.shevchenko@example.com",
        "phone": "+380504445566", "city": "Kyiv", "tier": "vip"},
    6: {"name": "Дмитро Ткаченко", "email": "dmytro.tkachenko@example.com",
        "phone": "+380685556677", "city": "Kharkiv", "tier": "standard"},
}

# -- Доставки ------------------------------------------------------
# promised_date - дата, яку бачив клієнт при оформленні;
# delivered_date - фактична дата (None, якщо ще їде).
SHIPMENTS: dict[int, dict] = {
    1: {"customer_id": 1, "carrier": "Нова Пошта", "promised_date": "2024-06-04",
        "delivered_date": "2024-06-04", "status": "delivered", "total_uah": 32000.0},
    2: {"customer_id": 1, "carrier": "Нова Пошта", "promised_date": "2024-06-04",
        "delivered_date": "2024-06-05", "status": "delivered", "total_uah": 1100.0},
    3: {"customer_id": 2, "carrier": "Укрпошта", "promised_date": "2024-06-08",
        "delivered_date": "2024-06-17", "status": "delivered", "total_uah": 6200.0},
    4: {"customer_id": 3, "carrier": "Нова Пошта", "promised_date": "2024-06-12",
        "delivered_date": "2024-06-12", "status": "delivered", "total_uah": 2800.0},
    5: {"customer_id": 3, "carrier": "Нова Пошта", "promised_date": "2024-06-12",
        "delivered_date": "2024-06-13", "status": "delivered", "total_uah": 1200.0},
    6: {"customer_id": 4, "carrier": "Meest", "promised_date": "2024-06-18",
        "delivered_date": "2024-06-18", "status": "delivered", "total_uah": 2250.0},
    7: {"customer_id": 5, "carrier": "Укрпошта", "promised_date": "2024-07-04",
        "delivered_date": "2024-07-09", "status": "delivered", "total_uah": 32000.0},
    8: {"customer_id": 5, "carrier": "Нова Пошта", "promised_date": "2024-07-04",
        "delivered_date": "2024-07-04", "status": "delivered", "total_uah": 2800.0},
    9: {"customer_id": 5, "carrier": "Нова Пошта", "promised_date": "2024-07-05",
        "delivered_date": "2024-07-05", "status": "delivered", "total_uah": 550.0},
    10: {"customer_id": 6, "carrier": "Meest", "promised_date": "2024-07-13",
         "delivered_date": None, "status": "in_transit", "total_uah": 6200.0},
    11: {"customer_id": 2, "carrier": "Нова Пошта", "promised_date": "2024-07-15",
         "delivered_date": "2024-07-15", "status": "delivered", "total_uah": 2400.0},
    12: {"customer_id": 3, "carrier": "Нова Пошта", "promised_date": "2024-07-23",
         "delivered_date": "2024-07-24", "status": "delivered", "total_uah": 750.0},
}

# -- Тікети підтримки ----------------------------------------------
TICKETS: dict[str, dict] = {
    "TKT-001": {"customer_id": 5, "order_id": 7, "category": "delivery",
                "subject": "Ноутбук приїхав на 5 днів пізніше обіцяної дати",
                "status": "open", "priority": "high", "created_at": "2024-07-09"},
    "TKT-002": {"customer_id": 2, "order_id": 3, "category": "quality",
                "subject": "Кавоварка приїхала з пошкодженим корпусом",
                "status": "in_progress", "priority": "high", "created_at": "2024-06-17"},
    "TKT-003": {"customer_id": 1, "order_id": 2, "category": "billing",
                "subject": "За бездротову мишу списано двічі",
                "status": "open", "priority": "medium", "created_at": "2024-06-06"},
    "TKT-004": {"customer_id": 3, "order_id": 12, "category": "billing",
                "subject": "Не надійшов чек на настільну лампу",
                "status": "resolved", "priority": "low", "created_at": "2024-07-24"},
    "TKT-005": {"customer_id": 6, "order_id": 10, "category": "refund",
                "subject": "Замовлення досі в дорозі, клієнт просить повернення",
                "status": "open", "priority": "medium", "created_at": "2024-07-20"},
    "TKT-006": {"customer_id": 4, "order_id": 6, "category": "tech",
                "subject": "Настільна лампа не вмикається після розпакування",
                "status": "in_progress", "priority": "medium", "created_at": "2024-06-20"},
}

# -- Журнал проведених повернень (єдині дані, що змінюються) -------
# Заповнюється лише ризиковим інструментом issue_refund після HITL-підтвердження.
REFUNDS: list[dict] = []


def reset_refunds() -> None:
    """Очистити журнал повернень - щоб демонстрації та тести були
    відтворюваними (сервер живе довше за один сценарій)."""
    REFUNDS.clear()


def delay_days(order_id: int) -> int | None:
    """Скільки днів затримки має замовлення.

    Returns:
        Кількість днів понад обіцяну дату (0, якщо вчасно), або None, якщо
        замовлення ще не доставлене - для нього затримку рахувати рано.
    """
    shipment = SHIPMENTS.get(order_id)
    if not shipment or not shipment.get("delivered_date"):
        return None
    promised = date.fromisoformat(shipment["promised_date"])
    delivered = date.fromisoformat(shipment["delivered_date"])
    return max((delivered - promised).days, 0)


def tickets_for_order(order_id: int) -> list[dict]:
    """Усі тікети, привʼязані до замовлення (з їхніми ID)."""
    return [
        {"ticket_id": tid, **t}
        for tid, t in TICKETS.items()
        if t["order_id"] == order_id
    ]
