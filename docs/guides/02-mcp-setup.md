# Подключение MCP к агентам

`git_advisor` умеет работать как MCP-сервер через stdio (JSON-RPC 2.0, поддержаны
новый и `Content-Length` протоколы). Агент сам найдет индексы через
`git_advisor_list_indexes` и сможет передавать `database` в каждый вызов.

## Автоматическая установка

```bash
python -m git_advisor install --target antigravity
```

Доступные цели: `antigravity`, `codex`, `cursor`, `hermes`.

Полезные флаги:

```bash
# только показать, что будет изменено
python -m git_advisor install --target cursor --dry-run

# зарегистрировать минимальный набор инструментов (экономит токены системного промпта)
python -m git_advisor install --target antigravity --preset minimal

# неблокирующий post-commit хук: обновляет индекс в фоне после коммита
python -m git_advisor install --target antigravity --post-commit-hook --repo /path/to/your-repo

# pre-commit хук: запускает быстрый gate --staged и останавливает коммит только на BLOCK
python -m git_advisor install --target antigravity --pre-commit-gate --repo /path/to/your-repo
```

Повторный запуск идемпотентен; перед изменением существующего конфига делается `.bak`.

## Ручная настройка

Пример для JSON-клиента (Antigravity / Cursor):

```json
{
  "mcpServers": {
    "git_advisor": {
      "command": "python",
      "args": ["-m", "git_advisor", "mcp-serve"]
    }
  }
}
```

Для Codex (TOML, `~/.codex/config.toml`):

```toml
[mcp_servers.git_advisor]
command = "python"
args = ["-m", "git_advisor", "mcp-serve"]
```

## Пресеты инструментов

`python -m git_advisor mcp-serve --preset <preset>`:

| Пресет | Что доступно |
|---|---|
| `minimal` | `list_indexes`, `advise`, `select_tests` |
| `review` | `minimal` + `optimize_structure`, `gate` |
| `refactor` | `review` + `verify_refactor`, `agent_loop` |
| `full` | все 7 инструментов (по умолчанию) |

`--read-only` отключает инструменты, которые запускают тесты/правки в песочнице
(`verify_refactor`, `agent_loop`), оставляя только чтение и анализ.


Пресет `review` (5 инструментов) используется по умолчанию в `git-advisor install` и рекомендуется для повседневной работы: он не платит токенами за полные 7 схем, оставляя `advise`, `select-tests`, `optimize-structure` и `gate` (плюс `list_indexes`).
