# Архитектура `git_advisor`

Одна страница: что где лежит и куда не лезть без необходимости.

```mermaid
flowchart LR
    Repo["Git repo"] --> Census["core/census.py"]
    Census --> Extract["extractors/ (AST, TS, C++, SCIP)"]
    Extract --> Store["core/index.py (SQLite + WAL)"]
    Store --> Advisor["advisor/ (grounding, ranker, audit, gate, verifier)"]
    Advisor --> Budget["advisor/budget.py (Full → Skeleton → Dropped)"]
    Budget --> Envelope["advisor/envelope.py (tier, freshness, truncation)"]
    Envelope --> CLI["cli/ commands"]
    Envelope --> MCP["advisor/mcp_server.py (stdio MCP)"]
```

## Пакеты

- **`git_advisor/core/`** — базовый слой: `git.py`, `graph.py`, `index.py` (SQLite, WAL,
  SCIP-guard), `snapshots.py`, `documents.py`, `source.py`, `census.py`,
  `dependency_paths.py`, `reuse_catalog.py`, `index_cache.py` (централизованный кэш).
- **`git_advisor/extractors/`** — язык и граф: `base.py` (оркестратор `Extractor`),
  `python_ast.py` (бывший `python_graph.py`), `typescript.py` + `typescript_graph.cjs`,
  `native_cpp.py`, `scip_overlay.py` (zero-dep proto3 wire-reader).
- **`git_advisor/advisor/`** — продукт: `advise.py`, `grounding.py`, `impact_ranker.py`,
  `calibration.py`, `outcomes.py`, `risk_model.py` (включая оси upstream/downstream),
  `test_selector.py`, `verifier.py`, `agent_loop.py`, `breaking.py`, `gate.py`,
  `budget.py`, `envelope.py`, `context_pack.py`, `freshness.py`,
  `dynamic_boundaries.py`, `mcp_server.py` и подпакет `audit/` (`clones`, `dead_code`,
  `misplacement`, `cycles`, `topology`, `shared`).
- **`git_advisor/cli/`** — точка входа `main.py` и группы команд: `core_cmds.py`,
  `mcp_cmds.py`, `viewer_cmds.py`, `research_cmds.py`, `install.py`.
- **`git_advisor/viewer/`** — локальный просмотрщик `viewer/app.py` и веб-ресурсы `web/`.
- **`git_advisor/research/`** — научный слой (JEPA, bubble forecast, project space,
  prospective-эксперименты, review workflow). Его можно не трогать для продуктовых задач.

## Совместимость старых импортов

Старые пути вроде `git_advisor.advise`, `git_advisor.git`, `git_advisor.python_graph`,
`git_advisor.advisor.structure_audit` работают через ленивый meta-path alias в
`git_advisor/__init__.py` (`LEGACY_ALIASES`). Физических файлов-шимов в корне больше нет.

## Принципы

- Быстро, локально, zero-GPU, одна SQLite-база, без обязательных внешних зависимостей.
- `analyze/read` команды не мутируют исходный репозиторий; `verify-refactor` работает в
  временном `git archive` checkout.
- Изменение схемы ответов делайте аддитивным (`envelope`, `truncation` и т.п.), чтобы не
  ломать MCP-клиентов и существующие бенчмарки.
