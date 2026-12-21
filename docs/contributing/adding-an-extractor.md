# Как добавить поддержку языка / фреймворка

1. **Определитесь с уровнем.**
   - Есть готовый компиляторный SCIP-генератор (`scip-go`, `scip-java`, ...) — не пишите
     парсер: достаточно собирать `.scip` в CI и передавать `--scip`.
   - Есть `tree-sitter` — добавьте экстрактор по образцу `extractors/native_cpp.py`.
   - Иначе — чистый Python-парсер по образцу `extractors/python_ast.py`.

2. **Контракт экстрактора.** Экстрактор получает `Graph`, пути файлов и (при наличии)
   lineage-id и наполняет граф узлами (`node.kind`, имя, путь, строка) и рёбрами
   `graph.add_edge(source, relation, target, path, line, method)`. Обязательно указывайте
   честный `method`: `scip`, `*-ast`, либо `heuristic-*` — по нему строится разбивка
   `SCIP / AST / HEURISTIC` в отчёте.

3. **Подключение.** В `extractors/base.py` выберите парсер по расширению; для нового
   метода обновите `EXTRACTOR_VERSION` — это инвалидирует кэш при переиндексации.

4. **Census.** Если у языка есть сгенерированные файлы (`.pb.go`, `_pb2.py`, `.min.js`),
   добавьте суффикс в `core/census.py` → `classify_file`, чтобы они не портили выдачу.

5. **Проверка.** Добавьте юнит-тест на маленьком примере исходника: ожидаемые узлы, рёбра,
   отсутствие дублей `CALLS`/`REFERENCES`, и прогоните:

```bash
python -m unittest tests.test_python_graph tests.test_census
python benchmarks/perf_gate.py
```

6. **Честность при обрыве.** Если парсер не умеет язык, `risk_model.structural_risk_axes`
   должен вернуть `unused_axes: [{"reason": "unsupported_language", ...}]` и
   `incomplete_walk: true` — не молчаливый `low`.
