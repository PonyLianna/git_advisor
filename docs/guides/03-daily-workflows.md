# Ежедневные сценарии

Во всех примерах `DB` — путь к SQLite-индексу (`--db repo.sqlite`).

## 1. Перед новой фичей: что затронет изменение

```bash
python -m git_advisor --db $DB advise "добавить проверку срока действия токена при логине" --llm-context
```

Смотрите в первую очередь на `files[].path`, `blast_radius` и `confidence_gate`. Если
`confidence_tier` равен `low` или `speculative`, агент честно говорит, что данных мало:
не делайте выводов о безопасности по такому ответу.

Нужны реальные строки кода вокруг найденных символов?

```bash
python -m git_advisor --db $DB advise "..." --llm-context --include-snippets
```

Сниппеты режутся по токен-бюджету (≤ 18000 символов бюджета `max_tokens` (по умолчанию)`), секреты вида `sk-...`, `ghp_...`,
`Bearer ...`, `AKIA...` и приватные ключи замазываются в `[REDACTED]`.

## 2. Перед рефакторингом: структура и песочная проверка

```bash
python -m git_advisor --db $DB optimize-structure --llm-context
python -m git_advisor --db $DB verify-refactor --candidate dead-1 --record
```

`verify-refactor` распаковывает базовый коммит через `git archive` во временный каталог,
применяет правки, запускает выбранные тесты и строит граф заново. Исходный репозиторий не
меняется. Итог: `CERTIFIED_SAFE` либо явный отказ (`REJECTED_TESTS_FAILED`,
`REJECTED_NEW_CYCLE`, `REJECTED_SYNTAX_ERROR`, `REJECTED_EDIT_ERROR`,
`REJECTED_BREAKING_API` при `--strict-api`).

Структурные правки тела функции и вставка после символа:

```json
[
  {"op": "replace_symbol_body", "path": "pkg/api.py", "name": "public_api", "body": "return x + y  # edited"},
  {"op": "insert_after_symbol", "path": "pkg/api.py", "name": "public_api", "content": "def extra():\n    return 42"}
]
```

Сохраните в `edits.json` и передайте `--edits edits.json`.

## 3. Перед коммитом: быстрый gate

```bash
python -m git_advisor --db $DB gate --staged
python -m git_advisor --db $DB gate --staged --strict-api
```

- `PASS` — всё чисто.
- `WARN` — сломан публичный API, превышен blast-radius порог (`--threshold`) или риск высок.
- `BLOCK` — новый жёсткий цикл импортов (или API-поломка при `--strict-api`).

Тесты gate не запускает, работает за доли секунды. Его же можно вызвать через MCP
инструментом `git_advisor_gate`.

## 4. Какие тесты запустить

```bash
python -m git_advisor --db $DB select-tests --file src/auth/session.py
git-advisor --db $DB select-tests --file src/auth/session.py --output selection.json
```

Ответ содержит минимальный набор тест-файлов и готовую команду запуска.
