"""
Міст між асинхронним MCP-клієнтом і синхронним графом LangGraph.

Проблема, яку вирішує модуль. `MultiServerMCPClient` з `langchain-mcp-adapters`
асинхронний: інструменти повертаються як async-tools, ресурси і промпти
читаються через `await`. Граф MAS у [mas_langgraph.py](mas_langgraph.py)
синхронний, бо чекпоінтер - `SqliteSaver` (синхронний, як у ДЗ2), і саме він
потрібен для `interrupt()` у HITL. Змішувати два світи «на місці» не вийде:
`asyncio.run()` всередині вузла графа піднімав би НОВИЙ event loop на кожен
виклик, а разом з ним - і новий процес MCP-сервера (stdio-транспорт живе
рівно стільки, скільки сесія).

Рішення: один фоновий потік з одним event loop, у якому один раз
відкривається сесія до сервера і живе до кінця роботи MAS. Синхронні обгортки
інструментів пересилають виклики у цей loop через
`asyncio.run_coroutine_threadsafe`. Тобто MCP-сервер стартує один раз, а не
на кожен tool call.

Чому сесія тримається відкритою, а не `client.get_tools()` на кожен виклик:
`get_tools()` без явної сесії піднімає власну сесію (а отже й процес сервера)
під кожен виклик. Для ризикового `issue_refund` це ще й функціонально
неправильно - журнал повернень живе у памʼяті процесу сервера, і при
перезапуску процесу перевірка «повернення вже проведено» просто зникла б.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient

SERVER_SCRIPT = str(Path(__file__).parent / "mcp_server.py")
SERVER_NAME = "support"

# Скільки чекати на відповідь MCP-сервера. Ліміт потрібен: без нього
# зависання сервера підвісило б увесь граф без жодного повідомлення.
CALL_TIMEOUT_SEC = 60.0


def _to_text(result: Any) -> str:
    """Звести відповідь MCP-інструмента до простого тексту.

    `langchain-mcp-adapters` віддає результат як список content-блоків
    (`[{"type": "text", "text": "..."}]`), а вузлам графа і журналу
    траєкторії потрібен рядок. Без цього зведення у промпт наступного кроку
    потрапляв би `repr` списку разом зі службовими `id` блоків.
    """
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        return str(result.get("text", result))
    if isinstance(result, (list, tuple)):
        parts = []
        for block in result:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text", block)))
            else:
                parts.append(str(getattr(block, "text", block)))
        return "\n".join(parts)
    return str(result)


class SupportMCP:
    """Синхронний фасад над MCP-сервером служби підтримки.

    Використання:

        with SupportMCP() as mcp:
            tools = mcp.tools                      # список LangChain-tools
            faq = mcp.read_resource("faq://shop")  # MCP Resource
            tpl = mcp.get_prompt("support_reply", {...})   # MCP Prompt
    """

    def __init__(self, server_script: str = SERVER_SCRIPT, server_name: str = SERVER_NAME):
        self.server_script = server_script
        self.server_name = server_name
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._error: BaseException | None = None
        self._client: MultiServerMCPClient | None = None
        self._session: Any = None
        self._async_tools: list[BaseTool] = []
        self.tools: list[BaseTool] = []

    # -- життєвий цикл ---------------------------------------------
    def __enter__(self) -> "SupportMCP":
        return self.start()

    def __exit__(self, *exc_info) -> None:
        self.close()

    def start(self) -> "SupportMCP":
        """Підняти фоновий loop, відкрити сесію MCP і завантажити інструменти."""
        self._thread = threading.Thread(target=self._run_loop, name="mcp-loop", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=CALL_TIMEOUT_SEC)
        if self._error:
            raise RuntimeError(f"Не вдалося підключити MCP-сервер: {self._error}")
        return self

    def _run_loop(self) -> None:
        """Тіло фонового потоку: власний event loop на весь час роботи."""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._serve())
        except BaseException as exc:  # noqa: BLE001 - помилку віддамо головному потоку
            self._error = exc
            self._ready.set()
        finally:
            self._loop.close()

    async def _serve(self) -> None:
        """Тримати сесію відкритою, доки головний потік не попросить закритись."""
        self._client = MultiServerMCPClient(
            {
                self.server_name: {
                    # Абсолютний шлях і той самий інтерпретатор, що й у MAS:
                    # відносний шлях ламається при запуску з іншої директорії,
                    # а системний python не має встановленого mcp.
                    "command": sys.executable,
                    "args": [self.server_script],
                    "transport": "stdio",
                    # Сервер пише свої логи у stderr, і вони змішуються з
                    # виводом демонстрацій. Глушимо саме у дочірньому процесі.
                    "env": {**os.environ, "PYTHONWARNINGS": "ignore",
                            "FASTMCP_LOG_LEVEL": "WARNING"},
                }
            }
        )
        async with self._client.session(self.server_name) as session:
            from langchain_mcp_adapters.tools import load_mcp_tools

            self._session = session
            self._async_tools = await load_mcp_tools(session)
            self.tools = [self._wrap(t) for t in self._async_tools]
            self._ready.set()
            # Утримуємо сесію відкритою; вихід з `async with` закриє процес сервера.
            while not self._stop.is_set():
                await asyncio.sleep(0.05)

    def close(self) -> None:
        """Закрити сесію та зупинити фоновий loop."""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)

    # -- виклики ---------------------------------------------------
    def _submit(self, coro) -> Any:
        """Виконати корутину у фоновому loop і дочекатись результату."""
        if self._loop is None:
            raise RuntimeError("MCP-міст не запущено: викличте start() або use with-блок")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=CALL_TIMEOUT_SEC)

    def _wrap(self, async_tool: BaseTool) -> BaseTool:
        """Обгорнути async MCP-tool у синхронний LangChain-tool.

        Схема аргументів і опис беруться з MCP-сервера як є - саме їх бачить
        модель, і саме вони мають лишитись єдиним джерелом правди про
        інструмент (сервер, а не копія опису в коді агента).
        """

        def _call(**kwargs: Any) -> str:
            try:
                return _to_text(self._submit(async_tool.ainvoke(kwargs)))
            except Exception as exc:  # noqa: BLE001 - помилка не має роняти граф
                return json.dumps(
                    {"status": "error", "error": f"MCP-виклик не вдався: {exc}"},
                    ensure_ascii=False,
                )

        return StructuredTool.from_function(
            func=_call,
            name=async_tool.name,
            description=async_tool.description,
            args_schema=async_tool.args_schema,
        )

    def call_tool(self, name: str, args: dict) -> str:
        """Викликати MCP-інструмент за назвою (використовується у HITL)."""
        tool = {t.name: t for t in self.tools}.get(name)
        if tool is None:
            return json.dumps(
                {"status": "error", "error": f"MCP-інструмент '{name}' не знайдено"},
                ensure_ascii=False,
            )
        return str(tool.invoke(args))

    def read_resource(self, uri: str) -> str:
        """Прочитати MCP Resource за URI (наприклад `faq://shop`).

        Читання йде через ТУ САМУ довгу сесію, що й виклики інструментів.
        `MultiServerMCPClient.get_resources()` піднімає нову сесію, а отже
        новий процес сервера - і ресурс `refunds://journal` показував би
        порожній журнал навіть одразу після проведеного повернення
        (перевірено: демонстрація HITL друкувала «0 записів» після approve,
        який щойно створив REF-001).
        """
        result = self._submit(self._session.read_resource(uri))
        parts = []
        for content in result.contents:
            parts.append(getattr(content, "text", None) or str(getattr(content, "blob", "")))
        return "\n".join(parts)

    def get_prompt(self, name: str, args: dict) -> str:
        """Отримати текст MCP Prompt із підставленими параметрами.

        Аргументи приводяться до рядків: у специфікації MCP `arguments`
        промпта - це `dict[str, str]`, і число в них валить виклик помилкою
        валідації на боці протоколу (а не сервера), тож `order_id=3` мовчки
        ламав би отримання шаблону.
        """
        args = {k: ("" if v is None else str(v)) for k, v in (args or {}).items()}
        # Та сама довга сесія, що й для інструментів і ресурсів.
        result = self._submit(self._session.get_prompt(name, arguments=args))
        return "\n".join(
            getattr(m.content, "text", str(m.content)) for m in result.messages
        )

    def tool_annotations(self) -> dict[str, dict]:
        """Метадані інструментів сервера: {назва: {readOnly, destructive}}.

        Саме звідси HITL дізнається, які виклики зупиняти, - зі слів сервера,
        а не зі списку назв, зашитого в агента.
        """
        result: dict[str, dict] = {}
        listing = self._submit(self._session.list_tools())
        for tool in listing.tools:
            ann = tool.annotations
            result[tool.name] = {
                "read_only": bool(getattr(ann, "readOnlyHint", False)) if ann else False,
                "destructive": bool(getattr(ann, "destructiveHint", False)) if ann else False,
                "title": getattr(ann, "title", "") if ann else "",
            }
        return result


if __name__ == "__main__":
    # Перевірка підключення без LLM: показує, що MAS справді бачить сервер.
    with SupportMCP() as client:
        print(f"Підключено MCP-сервер: {len(client.tools)} інструментів")
        for tool in client.tools:
            print(f"  - {tool.name}: {(tool.description or '').splitlines()[0]}")
        print("\nАнотації ризику:", json.dumps(client.tool_annotations(), ensure_ascii=False, indent=2))
        print("\nMCP Resource faq://shop (перші 200 символів):")
        print(client.read_resource("faq://shop")[:200])
        print("\nMCP Prompt support_reply:")
        print(client.get_prompt("support_reply", {
            "customer_name": "Софія", "issue_summary": "затримка доставки", "tone": "empathetic"})[:300])
        print("\nВиклик інструмента estimate_refund(order_id=7):")
        print(client.call_tool("estimate_refund", {"order_id": 7}))
