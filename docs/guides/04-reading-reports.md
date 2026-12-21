# Как читать ответы git_advisor

## `advise`

- **`files[]`** — файлы, которые чаще всего меняются вместе с похожими правками в истории.
  Это подсказка, а не приговор.
- **`blast radius`** — сколько файлов обычно затрагивает такая правка (интервал из истории).
- **`confidence_gate`** — можно ли доверять предсказанию: `confident`, `caution`, `abstain`.
- **`envelope.confidence_tier`** — человеческий итог: `high | medium | low | speculative`.
  `confidence_factors` объясняет, почему именно такой tier (мало истории, пробелы парсера,
  грязный индекс и т.п.).
- **`freshness`** появляется только если индекс устарел: есть новые коммиты после
  индексации, изменены файлы из фокуса или вы в другом `git worktree`, чем индексировали.
  Если поле отсутствует — всё свежее, лишних токенов не потрачено.
- **`llm_context`** — компактная версия для передачи модели. Бюджет обычно ≤ 350 токенов;
  при `include_snippets` добавляются сниппеты кода в пределах бюджета `max_tokens` (по умолчанию 18000; слайдер вьюера 500–4000), с нумерацией
  `<строка>\t<текст>` и без обрезки функции посередине.

## `gate`

- **`verdict`** — `PASS | WARN | BLOCK`.
- **`reasons[]`** — каждая причина с `code`, `severity`, `message`:
  `new_cycle`, `breaking_api`, `high_risk`, `blast_radius_exceeded`, `incomplete_walk`,
  `syntax_error`.
- **`risk_axes`** — раздельно `upstream` (кто вызывает затронутое) и `downstream` (что
  вызывает оно). Если обход оборвался на `max_hops`, `node_limit` или язык не
  поддерживается, это явно видно в `unused_axes`, а `incomplete_walk` равен `true`:
  риск не притворяется низким.
- **`elapsed_ms`** — внутреннее время проверки.

## `report` (GRAPH_REPORT.md)

```bash
python -m git_advisor --db $DB report --output GRAPH_REPORT.md
```

Markdown-отчёт содержит:

- доли рёбер по источнику: `SCIP` (компиляторный граф), `AST` (разбор кода) и `HEURISTIC`
  (эвристики/текстовые связи);
- **god nodes** — архитектурные хабы (узлы с высокой связностью, без файловых узлов и
  односвязных заглушек);
- **surprising connections** — неожиданные межмодульные мосты: единственное ребро между
  двумя модулями (`sole_bridge`) или связи низкой уверенности;
- найденные циклы импортов.

## `optimize-structure` и `verify-refactor`

- `predicted_outcome` — ожидаемая польза, риск и число затронутых вызывающих файлов.
- Вердикты верификатора: `CERTIFIED_SAFE`, `REJECTED_TESTS_FAILED`, `REJECTED_NEW_CYCLE`,
  `REJECTED_SYNTAX_ERROR`, `REJECTED_EDIT_ERROR`, `REJECTED_BREAKING_API`,
  `INCONCLUSIVE_BASELINE_FAILED`.
- В `breaking_api` перечислены поломки публичного API: удаление/переименование публичных
  функций и классов, смена сигнатур, удаление или смена маршрута FastAPI, удаление ORM-моделей.

## Что честно не обещает инструмент

- Это не полноценный type checker: для языков без локального AST-парсера граф строится
  через SCIP или эвристики.
- Прогнозы вероятностные; при малой истории `confidence_tier` будет низким.
- `gate` намеренно быстрый и не запускает тесты — они остаются за `select-tests` и
  `verify-refactor`.

## Как это показано в веб-вьюере

- Вкладка **Advise & Impact** показывает `envelope.confidence_tier`, факторы уверенности, `blast_radius`
  и `problem_risk`, а клик по файлу подсвечивает `witness_path` на графе.
- Вкладка **Graph & Topology** включает оверлеи God nodes / Bridges / Cycles / Blast radius и
  экспортирует `GRAPH_REPORT.md` кнопкой **Export report**.
- Вкладка **Audit & Refactor** показывает кандидатов `optimize-structure` и запускает
  `verify-refactor` асинхронно (кнопка **Verify in Sandbox**), включая `strict_api`.
- Вкладка **Pre-Commit Gate & Tests** показывает `verdict`, карточки причин, `risk_axes`
  (с явным `incomplete_walk`) и Smart Test Selector с `suite_reduction_pct`.
- Вкладка **Corpus & Setup** показывает `census` и готовит `.git-advisor.json` и MCP-конфиг.
- Бейдж **Freshness** в шапке соответствует `GET /api/freshness` (`commits_behind`, `stale_focus_files`,
  `diverged`, `worktree_mismatch`); кнопка **Re-index** переиндексирует локальный клон.
