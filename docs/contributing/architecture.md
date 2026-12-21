# Архитектура `git_advisor` (v1.0)

Одна страница: слои, направления зависимостей и границы продукта после финальной зачистки.

```mermaid
flowchart LR
    Git["Git repo"] --> Infra["infrastructure/ (git, extractors, SQLAlchemy/SQLite)"]
    Infra --> App["application/ (Indexing, Advise, Audit, Gate, TestSelector, Verifier)"]
    Core["core/ (index, graph, snapshots, direction, hurdle, structure, local_model)"] --> Infra
    Core --> App
    Domain["domain/ (entities, contracts, normalization, envelope)"] --> App
    Domain --> Infra
    App --> API["interfaces/api (FastAPI, auto-OpenAPI)"]
    App --> MCP["interfaces/mcp (typed stdio JSON-RPC)"]
    App --> CLI["interfaces/cli (Typer + query + installer)"]
    API --> Web["viewer/web (zero-build ES modules + local vendor)"]
```

Зависимости направлены строго внутрь: `interfaces -> application -> domain`; `infrastructure`
реализует порты `domain.contracts` (`UnitOfWork`, `GitClient`, `AuditRule`, `LanguageExtractor`)
и не импортирует `interfaces`. `domain/` — чистый Python + Pydantic, без диска, сети и SQL.

## Пакеты

- **`git_advisor/domain/`** — сущности (`Workspace`, `CommitRecord`, `GraphNode`,
  `FreshnessReport`), контракты, нормализация путей/текста/секретов и конверт ответа
  (`high/medium/low/speculative`).
- **`git_advisor/application/`** — сценарии `IndexingService`, `AdviseService`,
  `AuditService` (реестр `AuditRule`), `GateService`, `TestSelectorService`, `VerifyService`.
  Получают фабрику `UnitOfWork`; без `sqlite3`, `json.loads`/`json.dumps` и git-процессов.
- **`git_advisor/infrastructure/`** — SQLAlchemy UoW (SQLite WAL, `PRAGMA query_only`),
  `SubprocessGitClient`, реестр экстракторов, `pydantic-settings`.
- **`git_advisor/interfaces/`** — Typer CLI (`main.py` + `query.py` + `install.py`),
  MCP-сервер (`BaseTool`/`ToolRegistry`, JSON Schema из Pydantic), FastAPI (`create_app`,
  CSP/Origin middleware, OpenAPI `/docs`). Старый `argparse`-слой не входит в поставку.
- **`git_advisor/viewer/`** — Uvicorn-обёртка `Viewer`/`serve` на `127.0.0.1` и модульный
  zero-build фронтенд (`web/index.html`, `web/styles`, `web/src`, `web/vendor`).
  Legacy-страницы `/reuse`, `/planning` и их API удалены; соответствующие 404 защищены
  специальным guard-списком.
- **`git_advisor/core/`, `advisor/`, `extractors/`** — рабочий движок продукта:
  `core/direction.py` (action tags/роли/similarity), `core/hurdle.py` (TextHistory),
  `core/structure_embedding.py`, `core/graph_actions.py` (`observed_call_cycles`),
  `core/local_model.py` (локальный Ollama для `agent-loop` и `advise --ollama-model`),
  `advisor/plan_compare.py` (компактное сравнение планов для `advise --ollama-model`).

## Удалённый исследовательский слой

Каталоги `git_advisor/research/` (26 модулей) и старый `git_advisor/cli/` (argparse),
legacy-страницы вьюера и соответствующие тесты/фикстуры удалены из `main`. Полный
снимок до зачистки сохранён локально в ветке `archive/full-v1.0` и аннотированном теге
`archive/v1.0-pre-prune`. JEPA-код и JEPA-документация в рабочем дереве отсутствуют.

## Совместимость

Живые продуктовые пути импорта (`git_advisor.git`, `git_advisor.index`, `git_advisor.advise`,
`git_advisor.advisor.structure_audit` и др.) поддерживаются ленивым meta-path alias в
`git_advisor/__init__.py` (`LEGACY_ALIASES`). Алиасы на `research/`, `cli/` и удалённые
facade-модули (`advisor.envelope`, `advisor.mcp_server`, `viewer.app`) удалены; typed-
конверт и MCP-сервер импортируются из `domain.envelope` и `interfaces.mcp`.

## Тесты

- `tests/unit/` — домен и сервисы на `InMemoryUoW` (< 1 с, без SQLAlchemy).
- `tests/integration/` — SQLAlchemy UoW (commit/rollback/read-only), реестр экстракторов.
- `tests/contract/` — OpenAPI FastAPI и JSON Schema MCP-инструментов из Pydantic.
- `tests/test_*.py` — продуктовые сквозные и регрессионные проверки (advise, audit,
  select-tests, gate, verifier, agent-loop, MCP, viewer, indexing, embeddings/space_bridge).

## Принципы

- Быстро, локально, zero-GPU, одна SQLite-база.
- `analyze/read` команды не мутируют исходный репозиторий; `verify-refactor` работает в
  временном `git archive` checkout.
- Изменение схем ответов делайте аддитивным (`envelope`, `truncation` и т.п.), чтобы не
  ломать MCP-клиентов и существующие бенчмарки.
- `viewer/web` не требует npm/сборки; сторонние ассеты только локально в `vendor/`.
