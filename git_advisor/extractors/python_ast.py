import ast
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from sys import stdlib_module_names

from git_advisor.core.graph import Graph


ENDPOINT_METHODS = {"delete", "get", "head", "options", "patch", "post", "put", "trace"}


def dotted(expr: ast.AST | None) -> str:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        left = dotted(expr.value)
        return f"{left}.{expr.attr}" if left else ""
    return ""


def keyword(call: ast.Call | ast.ClassDef, key: str) -> ast.AST | None:
    return next((arg.value for arg in call.keywords if arg.arg == key), None)


def settings_assignments(body: list[ast.stmt]):
    for node in body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    yield target.id, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            yield node.target.id, node.value


@dataclass
class PythonFile:
    path: str
    module: ast.Module
    imports: dict[str, str] = field(default_factory=dict)
    values: dict[str, ast.AST] = field(default_factory=dict)
    symbols: dict[str, str] = field(default_factory=dict)
    routers: dict[str, ast.Call] = field(default_factory=dict)


class PythonGraph:
    def __init__(self, graph: Graph, files: dict[str, str], syntax: dict[str, ast.Module]):
        self.graph = graph
        self.files = files
        self.units = {path: PythonFile(path, tree) for path, tree in syntax.items()}
        self.modules: dict[str, set[str]] = defaultdict(set)
        for path in self.units:
            parts = list(PurePosixPath(path).with_suffix("").parts)
            if parts[-1] == "__init__":
                parts.pop()
            for index in range(len(parts)):
                self.modules[".".join(parts[index:])].add(path)
        self.routes: dict[tuple[str, str], list[tuple[str, str, ast.Call, str]]] = defaultdict(list)
        self.mounts: dict[tuple[str, str], list[tuple[tuple[str, str], str]]] = defaultdict(list)

    def build(self) -> None:
        for unit in self.units.values():
            self.declare(unit, unit.module.body)
        for unit in self.units.values():
            self.read_imports(unit)
        for unit in self.units.values():
            self.link_statements(unit, unit.module.body)
        for unit in self.units.values():
            for name, declaration in unit.routers.items():
                if dotted(declaration.func).split(".")[-1] == "FastAPI":
                    self.mount_app(unit, name)

    def symbol(self, unit: PythonFile, name: str, kind: str, line: int, parent: str) -> str:
        key = f"{self.files[unit.path]}::{name}"
        unit.symbols[name] = self.graph.add_node(key, kind, name, unit.path, line)
        self.graph.add_edge(parent, "CONTAINS", key, unit.path, line, "python-ast")
        return key

    def declare(self, unit: PythonFile, statements: list[ast.stmt], scope: str = "") -> None:
        parent = unit.symbols[scope] if scope else self.files[unit.path]
        for name, value in settings_assignments(statements):
            qualified = f"{scope}.{name}" if scope else name
            unit.values[qualified] = value
            if not scope and isinstance(value, ast.Call):
                factory = dotted(value.func).split(".")[-1]
                if factory in {"APIRouter", "FastAPI"}:
                    unit.routers[name] = value
                    self.symbol(unit, name, "application" if factory == "FastAPI" else "router", value.lineno, parent)

        for node in statements:
            if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            name = f"{scope}.{node.name}" if scope else node.name
            kind = "function"
            if isinstance(node, ast.ClassDef):
                table = next((value.value for name, value in settings_assignments(node.body)
                              if name == "__tablename__" and isinstance(value, ast.Constant)
                              and isinstance(value.value, str)), None)
                table_flag = keyword(node, "table")
                if table is None and isinstance(table_flag, ast.Constant) and table_flag.value is True:
                    table = node.name.lower()
                kind = "orm_model" if table else "class"
            model = self.symbol(unit, name, kind, node.lineno, parent)
            if kind == "orm_model":
                target = self.graph.add_node(f"table:{table}", "table", table, unit.path, node.lineno)
                self.graph.add_edge(model, "MAPS_TO", target, unit.path, node.lineno, "orm-declaration")
            self.declare(unit, node.body, name)

    def module_match(self, name: str) -> str | None:
        matches = self.modules.get(name, set())
        exact = name.replace(".", "/")
        if name.partition(".")[0] in stdlib_module_names:
            # A nested package such as flask/json cannot establish that `import json` is local.
            matches = matches & {exact + ".py", exact + "/__init__.py",
                                 "src/" + exact + ".py", "src/" + exact + "/__init__.py"}
        if len(matches) == 1:
            return next(iter(matches))
        paths = matches & {exact + ".py", exact + "/__init__.py"}
        return next(iter(paths)) if len(paths) == 1 else None

    def read_imports(self, unit: PythonFile) -> None:
        for node in unit.module.body:
            if isinstance(node, ast.Import):
                imports = [(alias.asname or alias.name.split(".")[0], alias.name,
                            alias.name if alias.asname else alias.name.split(".")[0]) for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                package = node.module or ""
                if node.level:
                    path = PurePosixPath(unit.path)
                    base = path.parts[:-node.level]
                    package = ".".join((*base, *([package] if package else [])))
                imports = [(alias.asname or alias.name, f"{package}.{alias.name}".lstrip("."), None)
                           for alias in node.names if alias.name != "*"]
            else:
                continue
            for local, full, binding in imports:
                unit.imports[local] = binding or full
                target = self.module_match(full) or self.module_match(full.rpartition(".")[0])
                if target and target != unit.path:
                    self.graph.add_edge(self.files[unit.path], "IMPORTS", self.files[target], unit.path,
                                        node.lineno, "python-import")

    def resolve(self, unit: PythonFile, name: str, scope: str = "") -> tuple[str, str] | None:
        if not name:
            return None
        prefix, _, tail = name.partition(".")
        if prefix in {"self", "cls"} and "." in scope:
            name = f"{scope.rpartition('.')[0]}.{tail}"
        enclosing = scope
        while enclosing:
            candidate = f"{enclosing}.{name}"
            if candidate in unit.symbols or candidate in unit.values:
                return unit.path, candidate
            enclosing = enclosing.rpartition(".")[0]
        if name in unit.symbols or name in unit.values:
            return unit.path, name

        imported = unit.imports.get(prefix)
        if imported:
            names = (f"{imported}.{tail}" if tail else imported).split(".")
            for i in range(len(names) - 1, 0, -1):
                path = self.module_match(".".join(names[:i]))
                symbol = ".".join(names[i:])
                if path and (symbol in self.units[path].symbols or symbol in self.units[path].values):
                    return path, symbol
        return None

    def string(self, unit: PythonFile, expr: ast.AST | None, seen=frozenset()) -> str | None:
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            return expr.value
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
            left = self.string(unit, expr.left, seen)
            right = self.string(unit, expr.right, seen)
            return left + right if left is not None and right is not None else None

        name = dotted(expr)
        target = self.resolve(unit, name)
        if target and target not in seen:
            owner, symbol = target
            return self.string(self.units[owner], self.units[owner].values.get(symbol), seen | {target})
        if isinstance(expr, ast.Attribute):
            instance = self.resolve(unit, dotted(expr.value))
            value = self.units[instance[0]].values.get(instance[1]) if instance else None
            if isinstance(value, ast.Call):
                owner = self.units[instance[0]]
                override = keyword(value, expr.attr)
                if override is not None:
                    return self.string(owner, override, seen)
                cls = self.resolve(owner, dotted(value.func))
                if cls:
                    attribute = (cls[0], f"{cls[1]}.{expr.attr}")
                    if attribute not in seen:
                        return self.string(self.units[cls[0]], self.units[cls[0]].values.get(attribute[1]),
                                           seen | {attribute})
        return None

    def link_statements(self, unit: PythonFile, statements: list[ast.stmt], scope: str = "") -> None:
        source = unit.symbols[scope] if scope else self.files[unit.path]
        for node in statements:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                name = f"{scope}.{node.name}" if scope else node.name
                for decorator in node.decorator_list:
                    if isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Attribute):
                        method = decorator.func.attr
                        router = self.resolve(unit, dotted(decorator.func.value))
                        if router and router[1] in self.units[router[0]].routers and method in ENDPOINT_METHODS:
                            self.routes[router].append((unit.path, name, decorator, method))
                if isinstance(node, ast.ClassDef):
                    class_key = unit.symbols.get(name)
                    for base in node.bases:
                        base_target = self.resolve(unit, dotted(base), scope)
                        if not base_target:
                            continue
                        base_key = self.units[base_target[0]].symbols.get(base_target[1])
                        if class_key and base_key and base_key != class_key:
                            self.graph.add_edge(class_key, "INHERITS", base_key, unit.path, node.lineno,
                                                "python-inheritance")
                self.link_statements(unit, node.body, name)
            else:
                parents = {child: parent for parent in ast.walk(node)
                           for child in ast.iter_child_nodes(parent)}
                for expr in ast.walk(node):
                    if isinstance(expr, ast.Call):
                        if isinstance(expr.func, ast.Attribute) and expr.func.attr == "include_router":
                            self.link_mount(unit, expr)
                        name = dotted(expr.func)
                        target = self.resolve(unit, name, scope)
                        key = self.units[target[0]].symbols.get(target[1]) if target else None
                        if key is not None:
                            relation = "USES_MODEL" if self.graph.nodes[key].kind == "orm_model" else "CALLS"
                            self.graph.add_edge(source, relation, key, unit.path, expr.lineno, "python-reference")
                        if isinstance(expr.func, ast.Attribute):
                            model = self.resolve(unit, dotted(expr.func.value), scope)
                            key = self.units[model[0]].symbols.get(model[1]) if model else None
                            if key and self.graph.nodes[key].kind == "orm_model":
                                self.graph.add_edge(source, "USES_MODEL", key, unit.path, expr.lineno, "python-reference")
                        if name.split(".")[-1] in {"select", "insert", "update", "delete"}:
                            for arg in expr.args:
                                model = self.resolve(unit, dotted(arg), scope)
                                key = self.units[model[0]].symbols.get(model[1]) if model else None
                                if key and self.graph.nodes[key].kind == "orm_model":
                                    self.graph.add_edge(source, "USES_MODEL", key, unit.path, expr.lineno, "orm-query")
                    elif isinstance(expr, (ast.Name, ast.Attribute)):
                        if isinstance(getattr(expr, "ctx", None), ast.Store):
                            continue
                        parent = parents.get(expr)
                        if isinstance(parent, ast.Call) and parent.func is expr:
                            continue
                        if isinstance(parent, ast.Attribute) and parent.value is expr:
                            continue
                        name = dotted(expr)
                        if not name:
                            continue
                        target = self.resolve(unit, name, scope)
                        key = self.units[target[0]].symbols.get(target[1]) if target else None
                        target_node = self.graph.nodes.get(key) if key else None
                        if (key and key != source and target_node
                                and target_node.kind in {"function", "class", "orm_model"}):
                            self.graph.add_edge(source, "REFERENCES", key, unit.path, expr.lineno,
                                                "python-value-ref")

    def link_mount(self, unit: PythonFile, call: ast.Call) -> None:
        parent = self.resolve(unit, dotted(call.func.value))
        args = call.args
        child = self.resolve(unit, dotted(args[0] if args else keyword(call, "router")))
        if not parent or parent[1] not in self.units[parent[0]].routers:
            return
        prefix_arg = keyword(call, "prefix")
        prefix = self.string(unit, prefix_arg) if prefix_arg is not None else ""
        if child is None or child[1] not in self.units[child[0]].routers or prefix is None:
            self.graph.diagnostic(unit.path, call.lineno, "unresolved_router_mount", "Router or prefix could not be resolved")
        else:
            self.mounts[parent].append((child, prefix))

    def mount_app(self, unit: PythonFile, name: str) -> None:
        app = unit.symbols[name]

        def walk(router: tuple[str, str], base: str, seen: frozenset) -> None:
            owner = self.units[router[0]]
            declaration = owner.routers[router[1]]
            prefix_arg = keyword(declaration, "prefix")
            prefix = self.string(owner, prefix_arg) if prefix_arg is not None else ""
            if prefix is None or router in seen:
                self.graph.diagnostic(owner.path, declaration.lineno, "unresolved_router_mount", "Dynamic prefix or router cycle")
                return
            base = base + prefix
            for handler_path, handler, decorator, method in self.routes[router]:
                handler_unit = self.units[handler_path]
                path_arg = decorator.args[0] if decorator.args else keyword(decorator, "path")
                path = self.string(handler_unit, path_arg)
                if path is None:
                    self.graph.diagnostic(handler_path, decorator.lineno, "unresolved_route", "Route path is dynamic")
                    continue
                self.http_route(app, handler_unit, handler, method.upper(), base + path, decorator.lineno)
            for child, mount in self.mounts[router]:
                walk(child, base + mount, seen | {router})

        walk((unit.path, name), "", frozenset())

    def http_route(self, app: str, unit: PythonFile, handler: str, method: str, path: str, line: int) -> None:
        path = "/" + path.lstrip("/")
        node = self.graph.add_node(f"{app}::{method} {path}", "endpoint", f"{method} {path}", unit.path, line)
        self.graph.add_edge(app, "MOUNTS", node, unit.path, line, "fastapi-router")
        self.graph.add_edge(node, "HANDLED_BY", unit.symbols[handler], unit.path, line, "fastapi-decorator")
