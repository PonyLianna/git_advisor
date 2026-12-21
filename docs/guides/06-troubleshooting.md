# Если что-то пошло не так

## `No module named pip`

В окружении без `pip` используйте:

```bash
uv pip install -e ".[embeddings,web]"
```

Для сборки wheel:

```bash
uv build
```

## Windows: `corepack` / `pnpm` не нужен

`git_advisor` — Python-проект; Node.js нужен только для TypeScript-экстрактора
(`typescript_graph.cjs`). Если Node не установлен, Python-часть работает полностью.

## Долгие пути и `PermissionError`

- Индексы по умолчанию вне репо пишутся в `~/.git-advisor/indexes/`; путь можно изменить
  переменной `GIT_ADVISOR_INDEX_CACHE_DIR`.
- Если остались гигабайтные локальные кэши (`.benchmark_cache`, `.pilot`), очистите их
  безопасно (на Windows снимет атрибут ReadOnly):

```bash
python scripts/clean_caches.py --dry-run
python scripts/clean_caches.py
```

## Предупреждения о CRLF

В репозитории добавлен `.gitattributes` (`* text=auto eol=lf`). Если Git всё ещё шумит,
выполните нормализацию линий один раз и перезапишите индекс.

## `scip-guard` ругается на понижение

Индекс уже содержит SCIP-рёбра, а вы запустили `index` без `--scip`. Передайте `--scip`
или явно разрешите откат: `--allow-scip-downgrade`.

## `advise` медленный или цифры не сходятся

- Первый вызов поднимает `numpy`; он может занять около секунды.
- После обновления кода или истории перестройте индекс: `index <repo> --limit 100`.
- Проверьте `freshness` в ответе: `stale` означает, что индекс отстаёт от `HEAD` или
  затронутые файлы грязные.

## Тесты

```bash
python -m unittest discover -s tests
# или параллельно (быстрее на многоядерной машине)
python scripts/test_fast.py
```

Для бенчмарка MCP без сети:

```bash
python benchmarks/mcp_benchmark.py
python benchmarks/perf_gate.py
```

## `git_advisor` не находится как команда

Пока пакет не установлен в PATH, запускайте через модуль:

```bash
python -m git_advisor --help
```

Либо установите проект в текущее окружение (`uv pip install -e ".[embeddings,web]"`).
