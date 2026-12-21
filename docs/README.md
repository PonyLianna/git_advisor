# Навигатор по документации

`git_advisor` — локальный анализатор Git-репозиториев: SQLite-индекс, граф зависимостей,
прогноз затронутых файлов, выбор минимальных тестов, песочная проверка рефакторингов
и MCP-сервер для кодинг-агентов.

## 🟢 Я пользователь

- [01-quickstart.md](guides/01-quickstart.md) — установка и первые 3 минуты: census → index → advise
- [02-mcp-setup.md](guides/02-mcp-setup.md) — подключение к Antigravity, Codex, Cursor, Hermes
- [03-daily-workflows.md](guides/03-daily-workflows.md) — четыре сценария: перед фичей, рефакторингом, коммитом и поиском тестов
- [04-reading-reports.md](guides/04-reading-reports.md) — что значат `gate`, `blast radius`, `confidence_tier`, `freshness` и `GRAPH_REPORT`
- [05-scip-and-languages.md](guides/05-scip-and-languages.md) — поддерживаемые языки и как подключить SCIP
- [06-troubleshooting.md](guides/06-troubleshooting.md) — Windows, `uv`, кэши и частые ошибки

## 🔵 Я контрибьютор

- [contributing/architecture.md](contributing/architecture.md) — карта модулей и правила, куда не лезть
- [contributing/adding-an-extractor.md](contributing/adding-an-extractor.md) — как добавить новый язык/фреймворк
- [contributing/testing-and-benchmarks.md](contributing/testing-and-benchmarks.md) — тесты, `perf_gate` и бенчмарки

## 🟣 Архив исследований

Исторические заметки по экспериментам (JEPA, bubble forecast, project space, размещения
и ревью) оставлены на прежних путях, чтобы не ломать ссылки. Начинать с них новому
разработчику не нужно.

- [01-pilot/README.md](01-pilot/README.md) — пилотный прогон на реальном репозитории
- [02-git-revisions/README.md](02-git-revisions/README.md) — сбор ревизий
- [03-architecture-graph/README.md](03-architecture-graph/README.md) — типизированный граф
- [04-structural-history/README.md](04-structural-history/README.md) — структурная история
- [05-embeddings/README.md](05-embeddings/README.md) — эмбеддинги и траектории
- [06-placement-baseline/README.md](06-placement-baseline/README.md) — baseline размещения
- [07-jepa-predictor/README.md](07-jepa-predictor/README.md) — JEPA-предиктор
- [08-review-report/README.md](08-review-report/README.md) — отчёт по review-процессу и релизу
- [project-space/README.md](project-space/README.md) — 3D-пространство документов и модулей
- [software-world-model.md](software-world-model.md) — общая модель мира ПО
