# Тесты, бенчмарки и производительность

## Быстрая проверка

```bash
# стандартный прогон
python -m unittest discover -s tests

# параллельный прогон (быстрее на многоядерных машинах)
python scripts/test_fast.py
```

Отдельные группы:

```bash
python -m unittest tests.test_census tests.test_python_graph
python -m unittest tests.test_budget_and_envelope
python -m unittest tests.test_breaking_and_gate
python -m unittest tests.test_scip_overlay tests.test_installer
```

## Упаковка

```bash
uv build
```

Проверьте, что в wheel попали `extractors/*.cjs` и `viewer/web/*`: это package-data в
`pyproject.toml`.

## Бенчмарки и перфоманс-гейт

```bash
# офлайн MCP benchmark (строит синтетический репозиторий, 7 инструментов + протокол)
python benchmarks/mcp_benchmark.py --output .benchmark_cache/mcp_stage.json

# лёгкий перфоманс + токен-бюджет гейт (< 1 минуты)
python benchmarks/perf_gate.py --repo .

# кросс-репозиторный transfer smoke
python benchmarks/cross_repo_transfer.py --quick
```

`perf_gate.py` проверяет: холодную и инкрементальную индексацию, p50/p95 `advise`,
бюджет компактного контекста (≤ 350 токенов), сниппеты (≤ 2000 токенов), время `gate`
(< 500 мс внутри) и `freshness` (< 80 мс). Результат пишется в JSON, exit code ≠ 0 при
провале любого порога.

## Полезные скрипты

- `scripts/clean_caches.py` — безопасная очистка `.benchmark_cache` / `.pilot` (снимает
  ReadOnly на Windows).
- `scripts/test_fast.py` — параллельный запуск классов/чанков unittest в подпроцессах.

## Правила для новых тестов

- Новую фичу закрывайте unit-тестом (чистая логика), integration-тестом (мини-git-репо +
  SQLite) и, если есть MCP-интерфейс, проверкой JSON-RPC контракта.
- Для MCP соблюдайте `isError: false` для восстановимых ошибок (`RecoverableToolGuidance`)
  и `isError: true` для нарушения `--read-only`/неверных типов.
- Любой новый параметр ответа делайте аддитивным и не ломайте существующие JSON-схемы.
