"""
Аналітична база магазину (SQLite у пам'яті) - перевикористано з ДЗ1/ДЗ2.

Три таблиці: customers (клієнти), products (товари), orders (замовлення).
База створюється у пам'яті один раз при імпорті модуля і використовується
read-only інструментами з [tools_legacy.py](tools_legacy.py).

Чому in-memory: у ДЗ3 жоден агент цю базу не змінює - ризикова дія одна
(повернення коштів) і живе вона на MCP-сервері, в іншому процесі. Тому
файлова база тут не дала б нічого, крім залежності від стану на диску.
Persistence у цій роботі стосується СТАНУ АГЕНТА (agent_state.db,
SqliteSaver), а не бізнес-даних магазину - це дві різні бази, див. README.

Операційні дані служби підтримки (тікети, доставки, контакти, журнал
повернень) живуть окремо, на боці MCP-сервера - [support_data.py](support_data.py).
"""

import sqlite3

# check_same_thread=False - LangGraph може виконувати вузли графа
# у різних потоках, тому спільне з'єднання має бути доступне з будь-якого.
_connection = sqlite3.connect(":memory:", check_same_thread=False)

ALLOWED_TABLES = {"customers", "products", "orders"}


def _seed_database(conn: sqlite3.Connection) -> None:
    """Створити схему та наповнити базу тестовими даними."""
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE customers (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            city TEXT NOT NULL,
            signup_date TEXT NOT NULL
        );

        CREATE TABLE products (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            category TEXT NOT NULL,
            price REAL NOT NULL
        );

        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL REFERENCES customers(id),
            product_id INTEGER NOT NULL REFERENCES products(id),
            quantity INTEGER NOT NULL,
            order_date TEXT NOT NULL,
            total REAL NOT NULL
        );
        """
    )

    customers = [
        (1, "Олена Коваль", "Kyiv", "2024-02-10"),
        (2, "Іван Петренко", "Lviv", "2024-03-05"),
        (3, "Марія Бондар", "Kyiv", "2024-04-18"),
        (4, "Андрій Мельник", "Odesa", "2024-05-01"),
        (5, "Софія Шевченко", "Kyiv", "2024-06-22"),
        (6, "Дмитро Ткаченко", "Kharkiv", "2024-07-14"),
    ]
    cur.executemany("INSERT INTO customers VALUES (?, ?, ?, ?)", customers)

    products = [
        (1, "Ноутбук ProBook 14", "Електроніка", 32000.0),
        (2, "Бездротова миша", "Електроніка", 550.0),
        (3, "Кавоварка EspressoMax", "Побутова техніка", 6200.0),
        (4, "Рюкзак Urban", "Аксесуари", 1200.0),
        (5, "Навушники SoundPro", "Електроніка", 2800.0),
        (6, "Настільна лампа LED", "Побутова техніка", 750.0),
    ]
    cur.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", products)

    orders = [
        (1, 1, 1, 1, "2024-06-01", 32000.0),
        (2, 1, 2, 2, "2024-06-01", 1100.0),
        (3, 2, 3, 1, "2024-06-05", 6200.0),
        (4, 3, 5, 1, "2024-06-10", 2800.0),
        (5, 3, 4, 1, "2024-06-10", 1200.0),
        (6, 4, 6, 3, "2024-06-15", 2250.0),
        (7, 5, 1, 1, "2024-07-01", 32000.0),
        (8, 5, 5, 1, "2024-07-01", 2800.0),
        (9, 5, 2, 1, "2024-07-02", 550.0),
        (10, 6, 3, 1, "2024-07-10", 6200.0),
        (11, 2, 4, 2, "2024-07-12", 2400.0),
        (12, 3, 6, 1, "2024-07-20", 750.0),
    ]
    cur.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", orders)

    conn.commit()


_seed_database(_connection)


def get_connection() -> sqlite3.Connection:
    """Повертає спільне з'єднання з тестовою базою магазину."""
    return _connection


def snapshot_counts() -> dict[str, int]:
    """Кількість рядків у кожній таблиці.

    Довідкова функція для налагодження: у ДЗ3 жоден агент цю базу не змінює,
    тому у демонстраціях вона не використовується (у ДЗ2 нею перевіряли
    наслідки HITL, зараз ту саму роль виконує ресурс `refunds://journal`
    на MCP-сервері).
    """
    cur = _connection.cursor()
    return {
        table: cur.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        for table in sorted(ALLOWED_TABLES)
    }
