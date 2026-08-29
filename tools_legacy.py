"""
Перевикористаний шар інструментів з ДЗ1 та ДЗ2 (`tools_legacy` = legacy layer).

Що саме звідки взято:

  • Чотири read-only Pydantic-інструменти (`list_tables`, `get_table_schema`,
    `execute_sql_query`, `explain_query_plan`) - ДЗ1, Завдання 1; у ДЗ2 вони
    були перевикористані майже без змін і сюди перенесені так само.
  • `run_tool` - спільна точка виконання інструменту з ДЗ2: будь-яка помилка
    перетворюється на ТЕКСТ, а не роняє граф.
  • RAG-інструмент `search_knowledge` (ChromaDB) живе в окремому модулі
    [knowledge.py](knowledge.py) - теж перевикористання з ДЗ2, Завдання 3.
    Доступ до нього тут через функцію `rag_tools()`, а не через імпорт на
    рівні модуля: імпорт `knowledge` піднімає ChromaDB і завантажує
    embedding-модель (кілька секунд), а `tools_legacy` імпортують і ті
    модулі, яким потрібні лише SQL-інструменти (guardrails, тести MCP).

Що у ДЗ3 змінилось: нічого в самих інструментах. Змінився контекст їх
використання - тепер це не інструменти одного агента, а спільний пул, з
якого кожен агент MAS отримує лише дозволений йому підмножинний набір
(allowlist у [guardrails.py](guardrails.py), Завдання 4).

Домен: аналітична база інтернет-магазину (таблиці customers, products,
orders). Ці інструменти НЕ змінюють дані. Ризикові дії у ДЗ3 винесені на
MCP-сервер ([mcp_server.py](mcp_server.py)) і проходять через HITL.

Кожен tool має:
  - Pydantic v2 модель параметрів з Field(description=...) - LLM бачить ці
    описи у схемі функції і за ними обирає інструмент та заповнює аргументи;
  - field_validator - валідація ДО виконання (помилка повертається агенту
    як текст, а не роняє граф);
  - докладний docstring з поясненням, КОЛИ саме інструмент варто викликати.
"""

import re
import sqlite3
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from db import ALLOWED_TABLES, get_connection

# Ключові слова, що змінюють дані або структуру бази - заборонені
# для read-only інструментів execute_sql_query / explain_query_plan.
_FORBIDDEN_KEYWORDS = (
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE",
    "ATTACH", "DETACH", "PRAGMA", "REPLACE", "TRUNCATE", "VACUUM",
)


def _reject_non_select(query: str) -> str:
    """Спільна перевірка: запит має бути одиночним SELECT без небезпечних слів."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("SQL-запит не може бути порожнім")
    if ";" in cleaned.rstrip(";"):
        raise ValueError(
            "Дозволено лише один SQL-оператор за раз (символ ';' всередині заборонено)"
        )
    if not re.match(r"^\s*SELECT\b", cleaned, flags=re.IGNORECASE):
        raise ValueError(
            "Дозволені лише SELECT-запити (цей інструмент працює у режимі read-only). "
            f"Отримано запит, що починається з: '{cleaned[:20]}...'. "
            "Змінювати дані магазину агент не може взагалі: єдина дія зі "
            "змінами - повернення коштів через MCP-інструмент issue_refund, "
            "і вона проходить через підтвердження оператора."
        )
    upper = cleaned.upper()
    for kw in _FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{kw}\b", upper):
            raise ValueError(
                f"Ключове слово '{kw}' заборонене у read-only інструменті. "
                "Змін даних цим інструментом не буває; ризикова дія у системі "
                "одна - issue_refund на MCP-сервері, з підтвердженням оператора"
            )
    return cleaned


# -- 1. list_tables ------------------------------------------------
class ListTablesInput(BaseModel):
    """Параметри для перегляду списку таблиць у базі даних."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name_contains: str = Field(
        default="",
        description=(
            "Необов'язковий підрядок для фільтрації назв таблиць "
            "(наприклад, 'ord' знайде 'orders'). Порожній рядок = усі таблиці."
        ),
    )

    @field_validator("name_contains")
    @classmethod
    def no_sql_injection_chars(cls, v: str) -> str:
        if re.search(r"[;'\"]|--", v):
            raise ValueError("Параметр фільтрації не може містити символи ; ' \" або '--'")
        if len(v) > 50:
            raise ValueError("Фільтр має бути не довшим за 50 символів")
        return v


@tool(args_schema=ListTablesInput)
def list_tables(name_contains: str = "") -> str:
    """Отримати список усіх таблиць бази даних магазину з кількістю рядків у кожній.

    Використовуйте цей інструмент ПЕРШИМ, коли не знаєте, які таблиці
    доступні у базі, або коли користувач питає "які є таблиці",
    "яка структура бази даних" тощо.

    Args:
        name_contains: підрядок для фільтрації назв таблиць (необов'язково).

    Returns:
        Список таблиць з кількістю рядків, по одній на рядок.
    """
    conn = get_connection()
    cur = conn.cursor()
    lines = []
    for table in sorted(ALLOWED_TABLES):
        if name_contains and name_contains.lower() not in table.lower():
            continue
        count = cur.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        lines.append(f"- {table} ({count} рядків)")
    if not lines:
        return "Таблиць, що відповідають фільтру, не знайдено."
    return "Доступні таблиці:\n" + "\n".join(lines)


# -- 2. get_table_schema -------------------------------------------
class GetTableSchemaInput(BaseModel):
    """Параметри для запиту схеми конкретної таблиці."""

    model_config = ConfigDict(str_strip_whitespace=True)

    table_name: str = Field(
        description="Точна назва таблиці ('customers', 'products' або 'orders')"
    )

    @field_validator("table_name")
    @classmethod
    def table_must_exist(cls, v: str) -> str:
        if not v:
            raise ValueError("Назва таблиці не може бути порожньою")
        if v.lower() not in {t.lower() for t in ALLOWED_TABLES}:
            raise ValueError(
                f"Таблиці '{v}' не існує. Доступні таблиці: {sorted(ALLOWED_TABLES)}"
            )
        return v.lower()


@tool(args_schema=GetTableSchemaInput)
def get_table_schema(table_name: str) -> str:
    """Отримати схему (назви колонок і типи) конкретної таблиці.

    Використовуйте цей інструмент, коли потрібно дізнатись, які колонки
    є у таблиці, ПЕРЕД тим як писати SQL-запит до неї. Спочатку викличте
    list_tables, якщо не впевнені у точній назві таблиці.

    Args:
        table_name: назва таблиці ('customers', 'products' або 'orders').

    Returns:
        Опис колонок таблиці: назва, тип, чи є PRIMARY KEY.
    """
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(f"PRAGMA table_info({table_name})")
    columns = cur.fetchall()
    lines = [f"Схема таблиці '{table_name}':"]
    for _, col_name, col_type, notnull, _default, pk in columns:
        flags = []
        if pk:
            flags.append("PRIMARY KEY")
        if notnull:
            flags.append("NOT NULL")
        flag_str = f" ({', '.join(flags)})" if flags else ""
        lines.append(f"  - {col_name}: {col_type}{flag_str}")
    return "\n".join(lines)


# -- 3. execute_sql_query ------------------------------------------
class ExecuteSqlQueryInput(BaseModel):
    """Параметри для виконання SELECT-запиту до бази даних."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(
        description=(
            "Повний SQL SELECT-запит, наприклад: "
            "\"SELECT name, city FROM customers WHERE city = 'Kyiv'\". "
            "Тільки SELECT - модифікація даних цим інструментом заборонена."
        )
    )
    limit: int = Field(
        default=10,
        description="Максимальна кількість рядків результату (1-100)",
    )

    @field_validator("query")
    @classmethod
    def validate_select_only(cls, v: str) -> str:
        return _reject_non_select(v)

    @field_validator("limit")
    @classmethod
    def limit_in_range(cls, v: int) -> int:
        if not 1 <= v <= 100:
            raise ValueError("Параметр limit має бути у діапазоні від 1 до 100")
        return v


@tool(args_schema=ExecuteSqlQueryInput)
def execute_sql_query(query: str, limit: int = 10) -> str:
    """Виконати SELECT-запит до бази магазину та отримати ФАКТИЧНІ ДАНІ.

    Використовуйте цей інструмент, коли потрібні реальні числа чи записи
    з таблиць customers, products, orders - порахувати, відфільтрувати
    чи об'єднати (JOIN) дані: "скільки клієнтів з Києва", "топ-3 клієнти
    за сумою замовлень", "сума замовлень за липень" тощо.
    НЕ використовуйте цей інструмент для питань про правила, політики чи
    визначення бізнес-метрик - для них є search_knowledge.

    Args:
        query: SQL SELECT-запит.
        limit: максимальна кількість рядків результату (1-100).

    Returns:
        Результат запиту у вигляді тексту (заголовки колонок + рядки)
        або повідомлення про помилку виконання.
    """
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute(query)
    except sqlite3.Error as e:
        return f"Помилка виконання SQL: {e}"

    columns = [desc[0] for desc in cur.description] if cur.description else []
    rows = cur.fetchmany(limit)
    if not rows:
        return "Запит виконано успішно, але результат порожній (0 рядків)."

    header = " | ".join(columns)
    body = "\n".join(" | ".join(str(v) for v in row) for row in rows)
    footer = f"\n(показано {len(rows)} з максимум {limit} рядків)"
    return f"{header}\n{body}{footer}"


# -- 4. explain_query_plan -----------------------------------------
class ExplainQueryPlanInput(BaseModel):
    """Параметри для аналізу плану виконання SELECT-запиту."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(
        description="SQL SELECT-запит, план виконання якого потрібно проаналізувати"
    )

    @field_validator("query")
    @classmethod
    def validate_select_only(cls, v: str) -> str:
        return _reject_non_select(v)


@tool(args_schema=ExplainQueryPlanInput)
def explain_query_plan(query: str) -> str:
    """Показати план виконання (EXPLAIN QUERY PLAN) для SELECT-запиту.

    Використовуйте цей інструмент, коли питання стосується ПРОДУКТИВНОСТІ
    конкретного запиту: чи використовується індекс, чи буде повне сканування
    таблиці, чому запит повільний. Для отримання самих даних -
    execute_sql_query.

    Args:
        query: SQL SELECT-запит для аналізу.

    Returns:
        Кроки плану виконання, які повертає SQLite.
    """
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute(f"EXPLAIN QUERY PLAN {query}")
    except sqlite3.Error as e:
        return f"Помилка аналізу плану: {e}"
    rows = cur.fetchall()
    lines = [f"  id={r[0]} parent={r[1]} detail={r[3]}" for r in rows]
    return "План виконання запиту:\n" + "\n".join(lines)


# Безпечні SQL-інструменти (виконуються без підтвердження людини).
SQL_TOOLS = [list_tables, get_table_schema, execute_sql_query, explain_query_plan]

# Історична назва з ДЗ1/ДЗ2 - лишена, щоб перенесений код читався так само.
TOOLS = SQL_TOOLS


def rag_tools() -> list:
    """Повернути RAG-інструменти з ДЗ2 (`search_knowledge` над ChromaDB).

    Імпорт зроблено всередині функції свідомо: `import knowledge` відкриває
    колекцію ChromaDB і підтягує embedding-модель, а цей модуль імпортують
    і ті компоненти, яким потрібні лише SQL-інструменти.
    """
    from knowledge import KNOWLEDGE_TOOLS

    return list(KNOWLEDGE_TOOLS)


def run_tool(tools_by_name: dict[str, Any], name: str, args: dict) -> str:
    """Безпечно виконати tool за назвою.

    Спільна точка виконання для executor-вузла (безпечні tools) та
    approval-вузла (ризиковий tool після підтвердження): будь-яка помилка
    перетворюється на ТЕКСТ, який повертається агенту як результат кроку.
    Граф не має падати через помилку в інструменті - агент повинен побачити
    помилку і мати шанс перепланувати.
    """
    tool_fn = tools_by_name.get(name)
    if tool_fn is None:
        return f"Помилка: інструмент '{name}' не знайдено"
    try:
        return str(tool_fn.invoke(args))
    except ValidationError as e:
        return f"Помилка валідації параметрів: {e.errors()[0]['msg']}"
    except Exception as e:  # noqa: BLE001 - інструмент не має "роняти" граф
        return f"Помилка виконання інструменту: {e}"
