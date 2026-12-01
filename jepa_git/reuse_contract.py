"""Check the proposed invocation and declared return shape of a Python callable."""

import ast
from dataclasses import dataclass
from inspect import Parameter, Signature


RETURN_SHAPES = {"any", "text", "context_manager", "none"}
CONTEXT_MANAGERS = {"IO", "TextIO", "BinaryIO", "TextIOWrapper", "ContextManager", "AbstractContextManager"}
OTHER_RETURNS = {"bool", "int", "float", "bytes", "dict", "list", "set", "tuple", "Callable", "Dict", "List", "Set", "Tuple"}


@dataclass(frozen=True)
class Binding:
    compatible: bool
    reason: str | None = None
    variadic_keywords: tuple[str, ...] = ()


def declaration(signature: str) -> ast.FunctionDef:
    tree = ast.parse(f"def candidate{signature}:\n    pass")
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("Expected one Python callable signature.")
    return tree.body[0]


def parsed_signature(signature: str) -> Signature:
    args = declaration(signature).args
    positional = [*args.posonlyargs, *args.args]
    required = len(positional) - len(args.defaults)
    parameters = []
    for i, arg in enumerate(positional):
        kind = Parameter.POSITIONAL_ONLY if i < len(args.posonlyargs) else Parameter.POSITIONAL_OR_KEYWORD
        parameters.append(Parameter(arg.arg, kind, default=Parameter.empty if i < required else None))
    if args.vararg:
        parameters.append(Parameter(args.vararg.arg, Parameter.VAR_POSITIONAL))
    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        parameters.append(Parameter(arg.arg, Parameter.KEYWORD_ONLY, default=Parameter.empty if default is None else None))
    if args.kwarg:
        parameters.append(Parameter(args.kwarg.arg, Parameter.VAR_KEYWORD))
    return Signature(parameters)


def check_invocation(signature: str, positional: int, keywords: tuple[str, ...]) -> Binding:
    if positional < 0 or len(set(keywords)) != len(keywords):
        raise ValueError("Use a nonnegative positional count and distinct keyword arguments.")
    try:
        parsed = parsed_signature(signature)
        bound = parsed.bind(*([None] * positional), **dict.fromkeys(keywords))
    except (SyntaxError, TypeError, ValueError) as error:
        return Binding(False, str(error))
    captured = tuple(sorted(keyword for name, value in bound.arguments.items()
                            if parsed.parameters[name].kind == Parameter.VAR_KEYWORD for keyword in value))
    return Binding(True, variadic_keywords=captured)


def return_shapes(node: ast.expr | None) -> set[str]:
    if node is None:
        return {"unknown"}
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return return_shapes(node.left) | return_shapes(node.right)
    if isinstance(node, ast.Constant):
        if node.value is None:
            return {"none"}
        if isinstance(node.value, str):
            try:
                annotation = ast.parse(node.value, mode="eval").body
            except SyntaxError:
                return {"unknown"}
            return {"unknown"} if isinstance(annotation, ast.Constant) else return_shapes(annotation)
    base = node.value if isinstance(node, ast.Subscript) else node
    name = base.attr if isinstance(base, ast.Attribute) else base.id if isinstance(base, ast.Name) else ""
    if isinstance(node, ast.Subscript):
        if name == "Optional":
            return {"none"} | return_shapes(node.slice)
        if name == "Union":
            items = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            return set().union(*(return_shapes(item) for item in items))
    if name == "str":
        return {"text"}
    if name in CONTEXT_MANAGERS:
        return {"context_manager"}
    if name in OTHER_RETURNS:
        return {"other"}
    return {"unknown"}


def check_return_shape(signature: str, expected: str) -> str:
    if expected not in RETURN_SHAPES:
        raise ValueError("Select a supported return shape.")
    if expected == "any":
        return "unconstrained"
    try:
        shapes = return_shapes(declaration(signature).returns)
    except (SyntaxError, ValueError):
        return "unknown"
    if shapes == {expected}:
        return "matches"
    if expected in shapes or "unknown" in shapes:
        return "unknown"
    return "mismatch"
