"""
Observability: трасування MAS у LangSmith (Завдання 5).

Навіщо це у мультиагентній системі. У ДЗ1 достатньо було trajectory.json:
агент один, кроків десяток, послідовність видно очима. У MAS питання інші -
який агент з'їв більшість токенів, де саме витрачено час, чому supervisor
відправив запит не туди. Локальний журнал відповідає на «що сталося»,
трасування - на «скільки це коштувало і де загальмувало», бо LangSmith бачить
кожен виклик LLM з токенами та латентністю, а trajectory.json - лише те, що
ми самі туди записали.

Налаштування зводиться до змінних оточення: `langchain-openai` і LangGraph
самі відправляють трейси, якщо `LANGSMITH_TRACING=true` і є ключ. Тому цей
модуль нічого не обгортає - він лише вмикає трасування, перевіряє
конфігурацію і дає теги/метадані, за якими прогони потім шукаються у
дашборді.

Окремо про EU-акаунти: з дефолтним US-ендпоінтом EU-ключ повертає 403 -
`LANGSMITH_ENDPOINT` має вказувати на eu.api.smith.langchain.com.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

DEFAULT_PROJECT = "hw3-mas-ecommerce-support"


def setup_tracing(project: str | None = None, verbose: bool = False) -> dict[str, Any]:
    """Увімкнути трасування LangSmith, якщо є ключ.

    Args:
        project: назва проєкту у LangSmith (інакше з LANGSMITH_PROJECT).
        verbose: надрукувати підсумок конфігурації.

    Returns:
        {"enabled": bool, "project": str, "endpoint": str, "reason": str} -
        `enabled=False` не є помилкою: MAS має працювати і без трасування,
        інакше відсутність ключа блокувала б усі демонстрації.
    """
    api_key = os.environ.get("LANGSMITH_API_KEY", "").strip()
    project = project or os.environ.get("LANGSMITH_PROJECT") or DEFAULT_PROJECT
    endpoint = os.environ.get("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")

    if not api_key:
        os.environ["LANGSMITH_TRACING"] = "false"
        status = {
            "enabled": False,
            "project": project,
            "endpoint": endpoint,
            "reason": "LANGSMITH_API_KEY не задано - трейси не надсилаються",
        }
    else:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_PROJECT"] = project
        os.environ["LANGSMITH_ENDPOINT"] = endpoint
        status = {"enabled": True, "project": project, "endpoint": endpoint, "reason": ""}

    if verbose:
        if status["enabled"]:
            print(f"LangSmith: увімкнено, проєкт '{project}' ({endpoint})")
        else:
            print(f"LangSmith: вимкнено ({status['reason']})")
    return status


def run_config(
    thread_id: str,
    scenario: str = "",
    agent_hint: str = "",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Скласти config для `app.invoke()`: thread_id + теги і метадані трейсу.

    Теги - те, за чим прогони фільтруються у дашборді. Без них 30 демо-запусків
    виглядають як 30 однакових рядків, і знайти серед них саме red-team-прогін
    неможливо.
    """
    tags = ["hw3-mas"]
    if scenario:
        tags.append(scenario)
    if agent_hint:
        tags.append(f"expected:{agent_hint}")

    metadata = {"thread_id": thread_id, "scenario": scenario, **(extra or {})}
    return {
        "configurable": {"thread_id": thread_id},
        "tags": tags,
        "metadata": metadata,
        # Стеля кроків усього графа - остання лінія оборони від зациклення
        # маршрутизації (per-agent ліміти живуть у safety.py).
        "recursion_limit": 40,
    }


def _run_url(client: Any, run: Any) -> str:
    """Посилання на конкретний трейс у веб-інтерфейсі LangSmith."""
    try:
        return client.get_run_url(run=run)
    except Exception:  # noqa: BLE001 - різні версії SDK по-різному будують URL
        return f"{project_url()}?peek={run.id}"


def export_traces(limit: int = 60, filepath: str | None = None) -> dict:
    """Вивантажити останні трейси проєкту у JSON (доказ, що трасування працює).

    Скріншот дашборда показує те саме, але його не можна перевірити командою.
    Тут ті самі дані - ієрархія вузлів MAS, токени, латентність - лежать у
    файлі, який перевіряючий може відкрити, не маючи доступу до нашого
    акаунта LangSmith.
    """
    from langsmith import Client

    # Шлях рахуємо від модуля, а не від CWD - як і всі інші артефакти,
    # інакше файл лягав би туди, звідки запустили команду.
    filepath = filepath or str(Path(__file__).parent / "langsmith_trace.json")
    status = setup_tracing()
    if not status["enabled"]:
        print(f"Експорт неможливий: {status['reason']}")
        return {}

    client = Client()
    # Лише кореневі запуски графа: MCP-інструменти теж трасуються окремими
    # рутами, і без фільтра експорт заповнювався б ними замість прогонів MAS.
    roots = list(
        client.list_runs(
            project_name=status["project"],
            is_root=True,
            filter='eq(name, "LangGraph")',
            limit=limit,
        )
    )
    runs = []
    for root in roots:
        children = list(client.list_runs(project_name=status["project"], trace_id=root.trace_id))
        # Вузли графа у порядку виконання - те, що у дашборді видно деревом.
        nodes = [
            {"name": c.name, "type": c.run_type,
             "ms": int(((c.end_time - c.start_time).total_seconds() * 1000)) if c.end_time else None,
             "tokens": c.total_tokens}
            for c in sorted(children, key=lambda c: c.start_time)
            if c.id != root.id
        ]
        runs.append({
            "run_id": str(root.id),
            "trace_url": _run_url(client, root),
            "name": root.name,
            "tags": root.tags,
            "started_at": root.start_time.isoformat() if root.start_time else None,
            "latency_ms": int((root.end_time - root.start_time).total_seconds() * 1000)
            if root.end_time and root.start_time else None,
            "total_tokens": root.total_tokens,
            "input": str(root.inputs)[:300],
            "node_count": len(nodes),
            "nodes": nodes[:40],
        })

    payload = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "project": status["project"],
        "endpoint": status["endpoint"],
        "project_url": project_url(),
        "total_runs_exported": len(runs),
        "total_tokens": sum(r["total_tokens"] or 0 for r in runs),
        "runs": runs,
    }
    Path(filepath).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Збережено {len(runs)} трейсів у {filepath} "
          f"({payload['total_tokens']} токенів разом)")
    return payload


def project_url() -> str:
    """Посилання на проєкт у веб-інтерфейсі LangSmith (для README).

    Веб-інтерфейс адресує проєкт за UUID, а не за назвою, тому шукаємо його
    через API. Якщо ключа немає - повертаємо посилання на список проєктів:
    краще робоче загальне, ніж конкретне, але непрацююче.
    """
    endpoint = os.environ.get("LANGSMITH_ENDPOINT", "")
    host = "https://eu.smith.langchain.com" if "eu." in endpoint else "https://smith.langchain.com"
    project = os.environ.get("LANGSMITH_PROJECT", DEFAULT_PROJECT)
    try:
        from langsmith import Client

        session = Client().read_project(project_name=project)
        return f"{host}/o/{session.tenant_id}/projects/p/{session.id}"
    except Exception:  # noqa: BLE001 - без ключа чи мережі лишаємось на загальному
        return f"{host}/projects (проєкт '{project}')"


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "export":
        export_traces()
        raise SystemExit(0)

    status = setup_tracing(verbose=True)
    if status["enabled"]:
        print(f"Дашборд проєкту: {project_url()}")
        print("Кожен виклик app.invoke() з config із run_config() потрапляє у цей проєкт.")
    else:
        print("Щоб увімкнути: додайте LANGSMITH_API_KEY у .env (див. .env.example).")
    print("\nПриклад config:", run_config("demo-1", scenario="eval", agent_hint="billing"))
