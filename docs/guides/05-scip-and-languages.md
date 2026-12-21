# Языки и SCIP

## Что работает из коробки

- **Python** — основной язык: AST-разбор (функции, классы, вызовы, импорты, декораторы,
  FastAPI-роуты, ORM-модели), `INHERITS` и `REFERENCES`, мёртвый код, клоны, циклы импортов.
- **TypeScript / JavaScript** — через `typescript_graph.cjs` (если установлен Node.js):
  символы, `IMPORTS`, `CALLS`, HTTP-связи.
- **C / C++** — если установлен `tree_sitter` (`.[native]`): include-пути, вызовы, классы.
- **Другие языки (Go, Java, Rust, C#, ...)** — базовые файловые узлы плюс **SCIP overlay**,
  если вы собрали SCIP-артефакт в CI.

## Как подключить SCIP

SCIP — это индекс символов от компилятора/тайпчекера (`scip-python`, `scip-java`,
`scip-typescript` и т.д.). `git_advisor` читает бинарный `.scip` без `protobuf` (чистый
wire-reader) и накладывает его только на tip-снимок:

```bash
# пример для Python
scip-python index . --output index.scip

# наложить SCIP на последний коммит
python -m git_advisor --db repo.sqlite index /path/to/your-repo --scip index.scip --limit 100
```

После наложения кросс-файловые ссылки получают `method="scip"` и попадают в bucket `SCIP`
в отчёте `report`.

### Защита от тихой перезаписи (`scip-guard`)

Если индекс уже содержит SCIP-покрытие, повторный `index` **без** `--scip` завершится
ошибкой, чтобы не потерять компиляторные рёбра. Осознанный откат:

```bash
python -m git_advisor --db repo.sqlite index /path/to/your-repo --allow-scip-downgrade
```

## Как расширять

Если хотите добавить язык без SCIP и `tree-sitter` — см.
[adding-an-extractor.md](../contributing/adding-an-extractor.md).

Пока для языка нет парсера, `gate` и `advise` не делают вид, что риск нулевой: в
`risk_axes.unused_axes` появится `unsupported_language`, а `incomplete_walk = true`.
