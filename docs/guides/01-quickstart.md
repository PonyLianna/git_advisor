# Быстрый старт за 3 минуты

Нужны Python 3.10+ и Git. Для `advise` и `optimize-structure` нужен `numpy`
(он входит в extra `embeddings`).

## 1. Установка

Если `pip` есть в окружении:

```bash
pip install -e ".[embeddings,web]"
```

Если `pip` нет (частая ситуация и на Windows), используйте `uv`:

```bash
uv pip install -e ".[embeddings,web]"
```

Проверка:

```bash
python -m git_advisor --help
```

## 2. Что внутри репозитория (необязательно)

`census` за секунду показывает, какие файлы код, тесты, фикстуры и сгенерированное, и что
стоит исключить из индекса:

```bash
python -m git_advisor census /path/to/your-repo
```

Чтобы записать рекомендуемые исключения в `.git-advisor.json` (файл опционален и создаётся
только по явному флагу):

```bash
python -m git_advisor census /path/to/your-repo --write-config
```

## 3. Построить индекс

```bash
python -m git_advisor --db repo.sqlite index /path/to/your-repo --limit 100
```

Без `--db` и без локального `.git-advisor.sqlite` индекс сохраняется в
`~/.git-advisor/indexes/<slug>-<sha256(realpath)[:12]>.sqlite` (удобно, если не хотите
мусорить в репозитории).

## 4. Спросить советника

```bash
python -m git_advisor --db repo.sqlite advise "fix token refresh expiry on login" --llm-context
```

В ответе компактный контекст для LLM: ранжированные файлы, оценка числа затронутых файлов
(`blast radius`), уровень риска и `confidence_tier`. Обычно укладывается в 200–330 токенов.

## 5. Проверить изменения перед коммитом

```bash
python -m git_advisor --db repo.sqlite gate --staged
```

Быстрый (`< 500 мс`) ответ `PASS | WARN | BLOCK` без запуска тестов: новые циклы импортов
дают `BLOCK`, изменения публичного API — `WARN` (или `BLOCK` с `--strict-api`), большой
радиус изменений — `WARN`.

Дальше: [подключение MCP](02-mcp-setup.md) или [ежедневные сценарии](03-daily-workflows.md).

## 6. Веб-вьюер (`view`)

```bash
python -m git_advisor --db repo.sqlite view
```

Вьюер открывается на `127.0.0.1` и работает без сборки и CDN. В шапке — переключатель
индексов, бейджи **Freshness** (кнопка **Re-index** появляется при отставании) и **SCIP / AST only**,
переключатель тёмной/светлой темы и меню **Research Lab** (3D project space, embeddings,
placement, reuse planner, compare plans — старые маршруты `/reuse` и `/planning` сохранены).

Пять вкладок:

1. **Advise & Impact** — естественный запрос, фильтры `path:`, `name:`, `kind:`, `Include code snippets`
   с бюджетом; результат показывает `confidence_tier`, `confidence_factors`, шкалу `Blast Radius 90% CI`,
   `problem_risk`, ранжированные файлы (клик центрирует граф и рисует `witness_path`), сниппеты и
   кнопку **Copy LLM context**; предупреждения `dynamic_boundaries` раскрываются внизу.
2. **Graph & Topology** — граф с оверлеями **God nodes**, **Bridges**, **Cycles**, **Blast radius**,
   пунктиром для `HEURISTIC` рёбер, цветами `INHERITS`/`REFERENCES`/`symbol`; при > 160 узлах
   директории сворачиваются в кластеры (клик/двойной клик раскрывает). Кнопки **Export report**
   (скачивает `GRAPH_REPORT.md`) и быстрые действия в инспекторе: **Select tests**, **Show Blast Radius**,
   **Run Gate on file**, **Copy path:line**.
3. **Audit & Refactor** — кандидаты `optimize-structure` с фильтрами Dead code / AST clones / Cycles /
   Misplaced, подсветкой на графе, **Verify in Sandbox** (вердикт, дельта графа, подобранные тесты)
   и тумблером **Strict API**.
4. **Pre-Commit Gate & Tests** — светофор `PASS | WARN | BLOCK` с блоками причин (`new_cycle`,
   `breaking_api`, `high_risk`, `blast_radius_exceeded`, `incomplete_walk`), 2-осевой риск
   Upstream/Downstream и Smart Test Selector с объяснением причин выбора тестов и **Copy test command**.
5. **Corpus & Setup** — `census` (доли code/test/fixture/generated, таблица языков), рекомендованные
   исключения с **Apply .git-advisor.json**, подсказки SCIP и мастер MCP-подключения для Antigravity,
   Codex, Cursor и Hermes (готовый JSON/TOML/YAML-сниппет и CLI-команда, кнопка Copy).

Горячие клавиши: `/` — поиск по узлам, `1–5` — вкладки, `F` — Fit, `Esc` — сброс фокуса.
В режиме `--forecast-only` мутирующие кнопки и маршруты (`connect`, `verify-refactor`, `gate`,
`exclude`, `reindex`, переключение индексов) скрыты и возвращают 404/403 на сервере.
