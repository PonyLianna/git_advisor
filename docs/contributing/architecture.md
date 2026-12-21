# Архитектура `git_advisor` (v1.0)

Одна страница: слои, направления зависимостей и куда не лезть без необходимости.

```mermaid
flowchart LR
    Git["Git repo"] --> Infra["infrastructure/ (git, extractors, SQLAlchemy/SQLite)"]
    Infra --> App["application/ (Indexing, Advise, Audit, Gate, TestSelector, Verifier)"]
    Domain["domain/ (entities, Pydantic contracts, normalization, envelope)"] --> App
    Domain --> Infra
    App --> API["interfaces/api (FastAPI, auto-OpenAPI)"]
    App --> MCP["interfaces/mcp (typed stdio JSON-RPC)"]
    App --> CLI["interfaces/cli (Typer)"]
    API --> Web["viewer/web (ES modules + vendored Chart/Cytoscape)"]
```

Зависимости направлены строго внутрь: `interfaces -> application -> domain`; `infrastructure`
реализует порты `domain.contracts` (`UnitOfWork`, `GitClient`, `AuditRule`, `LanguageExtractor`)
и не импортирует `interfaces`. `domain/` — чистый Python + Pydantic, без диска и сети.

## Пакеты

- **`git_advisor/domain/`** — сущности (`Workspace`, `CommitRecord`, `GraphNode`,
  `FreshnessReport`), контракты (`UnitOfWork`, репозитории, `GitClient`, `AuditRule`,
  `LanguageExtractor`, `ProgressSink`), нормализация путей/текста/секретов, модели
  конверта ответа (`high/medium/low/speculative`) и форматы артефактов.
- **`git_advisor/application/`** — сценарии: `IndexingService`, `AdviseService`,
  `AuditService` (с расширяемым реестром `AuditRule`), `GateService`,
  `TestSelectorService`, `VerifyService`. Получают фабрику `UnitOfWork`; прямых
  `sqlite3`/`json.loads`/`json.dumps`/гита здесь нет.
- **`git_advisor/infrastructure/`** — адаптеры: `db/` (`SqlAlchemyUoW`, ORM-модели, WAL и
  read-only `PRAGMA query_only`), `git/subprocess_git.py`, `extractors/` (реестр и Python/TS/C++
  экстракторы), `config/` (`pydantic-settings`), `local_model/` (опциональный Ollama-клиент).
- **`git_advisor/interfaces/`** — доставка: `cli/` (Typer + тонкие команды),
  `mcp/` (`BaseTool`/`ToolRegistry` с JSON Schema из Pydantic, stdio сервер),
  `api/` (`create_app` FastAPI, DI через `make_uow`, CSP/Origin middleware, OpenAPI `/docs`).
- **`git_advisor/viewer/server.py`** — `Viewer`/`serve`: Uvicorn на `127.0.0.1`, потокобезопасный
  `Viewer` API для тестов; статика — `viewer/web/` (`index.html`, `styles/*`, `src/*`, `vendor/*`).
- **`git_advisor/core/`, `advisor/`, `extractors/`, `cli/`, `research/`** — действующий
  движок анализа/исследований, который вызывается сервисами через адаптеры; интерфейсы
  (`api`, `mcp`, `cli`) не обращаются к `sqlite3` и JSON-парсингу напрямую.
- **`git_advisor/research/`** — исследовательский слой (planning/reuse/review workflow и др.).
  Тяжёлое JEPA-оборудование удалено из продукта; научные модули не обязательны для CLI/MCP.

## Совместимость

Старые пути импорта (`git_advisor.advise`, `git_advisor.git`, `git_advisor.python_graph`,
`git_advisor.advisor.structure_audit` и т.д.) поддерживаются ленивым meta-path alias в
`git_advisor/__init__.py` (`LEGACY_ALIASES`) на период миграции; физических файлов-шимов в
корне нет. Публичные сигнатуры CLI, MCP-инструментов и HTTP-эндпоинтов сохранены
контрактными тестами в `tests/contract/`.

## Тесты

- `tests/unit/` — доменные модели/нормализация/конверт и сервисы на `InMemoryUoW` (без диска,
  суммарно < 5 с).
- `tests/integration/` — SQLAlchemy UoW (commit/rollback/read-only), реестр экстракторов.
- `tests/contract/` — OpenAPI FastAPI и JSON Schema MCP-инструментов из Pydantic.
- `tests/test_*.py` — существующие сквозные и регрессионные проверки движка/вьюера.

## Принципы

- Быстро, локально, zero-GPU, одна SQLite-база.
- `analyze/read` команды не мутируют исходный репозиторий; `verify-refactor` работает в
  временном `git archive` checkout.
- Изменение схем ответов делайте аддитивным (`envelope`, `truncation` и т.п.), чтобы не
  ломать MCP-клиентов и существующие бенчмарки.
- `viewer/web` не требует npm/сборки; сторонние ассеты только локально в `vendor/`.
